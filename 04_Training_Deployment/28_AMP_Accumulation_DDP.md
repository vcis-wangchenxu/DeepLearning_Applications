# 第28章 AMP、梯度累积和DDP：在SCNet上组织训练

> 阶段4 · 工程化训练与部署。本章先跑通单进程，再按实际可见设备数量使用torchrun。

## 28.1 本章产出

同一份训练代码支持FP32、FP16/BF16自动混合精度、梯度累积和一设备一进程的DDP。保存的是未包裹DDP的基础模型权重，因此恢复时不会出现额外的 `module.` 前缀。

你此前的环境通过 `torch.cuda` 接口访问异构加速卡。本章沿用该接口；它不意味着底层硬件一定是NVIDIA。只有实际可见两张卡、平台通信后端已配置好时才运行双卡命令。CPU烟测与双进程Gloo检查不能证明SCNet的RCCL/NCCL通信栈已经就绪。

## 28.2 三个问题分开理解

**AMP降低部分算子的数值精度。** 模型参数通常仍以FP32保存；`autocast`选择算子精度。FP16路径使用GradScaler缩放损失，反向结束后反缩放、裁剪、再更新[1]。BF16是否更快、是否支持，由平台算子和硬件决定；代码可以表达该模式，但不要根据CUDA名称推断能力。

**梯度累积改变一次更新看见的样本数量。** 全局有效batch约为：

$$B_{global}=B_{micro}\times A\times W.$$

其中A为累积次数、W为进程数。最后一个窗口可能没有A个micro-batch。本章先收集本窗口，再按实际样本数除损失；因此最后短批次不会被固定除以A而低估。

**DDP同步各进程梯度。** 每个进程持有一个完整模型副本，数据用DistributedSampler划分，优化器各自执行相同更新[2]。不同进程并不会自动获得不同数据。本章用 `set_epoch` 改变每个epoch的分片随机顺序，用 `no_sync` 避免在累积中间步骤重复通信。

| 关键实现 | 目的 |
|---|---|
| 损失使用sum再除本窗口样本数 | 正确加权不等长micro-batch |
| 只有窗口末尾unscale/step/update | 不混合不同缩放尺度的梯度 |
| rank0用基础模型做验证 | 避免只调用一个DDP副本导致集合通信等待 |
| 只由rank0写权重和SwanLab | 避免重复实验和并发写文件 |
| 训练采样器drop_last=True | 避免为凑齐各rank长度而重复训练样本 |

这里网络不含BN，便于理解累积与大batch的关系。真实含BN/随机增强/Dropout的网络即使总batch相同，训练过程也不严格等价。DDP中的训练统计先汇总loss总和、正确数和样本数，再计算比值，避免平均各rank均值时产生加权错误。

## 28.3 数据准备与完整代码

在独立目录保存下面的两个文件；`core.py`在本章完整给出，不来自任何其他章节。

```bash
mkdir -p /root/CxW/dl_ch28_01
cd /root/CxW/dl_ch28_01
```

已有数据目录应包含 `data_batch_1` 至 `data_batch_5`、`test_batch`；使用 `--root` 可以指定其他位置。数据来源为[CIFAR-10官网](https://www.cs.toronto.edu/~kriz/cifar.html)。每类从原训练集划出500张验证图，合计45,000训练、5,000验证；测试集10,000张独立保留。均值和标准差只由训练索引计算，Dataset负责转换float32与标准化，DataLoader负责组批。

沿用平台已有的Python3.11/PyTorch2.7.1/NumPy环境；常规部分无需torchvision。真实训练前在终端完成一次 `swanlab login`，不要把API Key写入教程或代码。`start_run`先关闭此前报错的动态硬件监控，再创建云端实验；手动记录的loss和指标不受影响。

复制顺序：先 `core.py`，再 `main.py`。正式训练默认 `cuda:0`，CPU可加 `--device cpu`。`--smoke`使用CPU合成输入进行程序检查，既不下载数据，也不初始化SwanLab；它的loss不是经典数据集上的实验成绩。

### 文件：`core.py`

<!-- file: core.py -->
```python
from pathlib import Path
import pickle
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CIFAR(Dataset):
    def __init__(self, images, labels, indices, mean, std, rotation=0):
        self.images, self.labels, self.indices = images, labels, indices
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self.rotation = rotation

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        x = torch.from_numpy(self.images[i].copy()).float() / 255
        x = (x - self.mean) / self.std
        x = torch.rot90(x, self.rotation, (1, 2))
        return x, int(self.labels[i])


def build_data(root, batch=64, seed=42, rotation=0):
    root = Path(root)

    def read(name):
        # 只读取官方下载、来源可信的 CIFAR-10 Python batch。
        with (root / name).open("rb") as f:
            item = pickle.load(f, encoding="bytes")
        return item[b"data"].reshape(-1, 3, 32, 32), np.array(item[b"labels"])

    pieces = [read(f"data_batch_{i}") for i in range(1, 6)]
    images = np.concatenate([p[0] for p in pieces])
    labels = np.concatenate([p[1] for p in pieces])
    test_x, test_y = read("test_batch")
    rng = np.random.default_rng(seed)
    train_ids, val_ids = [], []
    for c in range(10):
        ids = rng.permutation(np.flatnonzero(labels == c))
        val_ids.extend(ids[:500])
        train_ids.extend(ids[500:])
    train_ids, val_ids = np.array(train_ids), np.array(val_ids)
    mean, std = [], []
    for c in range(3):
        channel = images[train_ids, c].astype(np.float32) / 255
        mean.append(float(channel.mean()))
        std.append(float(channel.std()))
    train = CIFAR(images, labels, train_ids, mean, std, rotation)
    val = CIFAR(images, labels, val_ids, mean, std, rotation)
    test = CIFAR(test_x, test_y, np.arange(len(test_y)), mean, std, rotation)
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch_size=batch, shuffle=True, generator=generator),
        DataLoader(val, batch_size=batch),
        DataLoader(test, batch_size=batch),
    )


class Net(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.hidden = nn.Linear(2 * width, 128)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        z = self.pool(self.features(x)).flatten(1)
        return self.head(torch.relu(self.hidden(z)))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return {"loss": total / n, "accuracy": correct / n}


def train_epoch(model, loader, optimizer, device):
    model.train()
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return {"loss": total / n, "accuracy": correct / n}


def start_run(name, config):
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(project="deep-learning-tutorial", experiment_name=name, config=config)
    return swanlab


def fit(model, train, val, device, epochs, path, log, prefix="", lr=3e-4):
    model.to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4
    )
    best = -1.0
    for epoch in range(1, epochs + 1):
        tr = train_epoch(model, train, optimizer, device)
        va = evaluate(model, val, device)
        row = {
            f"{prefix}train/loss": tr["loss"],
            f"{prefix}train/accuracy": tr["accuracy"],
            f"{prefix}val/loss": va["loss"],
            f"{prefix}val/accuracy": va["accuracy"],
        }
        print(epoch, row, flush=True)
        log.log(row)
        if va["accuracy"] > best:
            best = va["accuracy"]
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def smoke(model=None):
    torch.set_num_threads(1)
    set_seed(42)
    model = Net() if model is None else model
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-3
    )
    x, y = torch.randn(4, 3, 32, 32), torch.arange(4)
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    grads = [
        p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
    ]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert torch.isfinite(loss)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        assert model(x).shape == (4, 10)
    print("SMOKE_OK", float(loss.detach()))
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
import os
from contextlib import nullcontext
from itertools import islice
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
from core import Net, build_data, set_seed, evaluate, start_run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--amp", choices=["off", "fp16", "bf16"], default="off")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    assert a.accum >= 1
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if a.smoke:
        a.device, a.epochs, a.batch = "cpu", 1, 2
        torch.set_num_threads(1)
    device = torch.device(
        f"cuda:{local_rank}" if world > 1 and a.device.startswith("cuda") else a.device
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if a.amp == "fp16" and device.type != "cuda":
        raise ValueError(
            "本章 fp16 路径用于支持 CUDA API 的设备；CPU 使用 off 或 bf16。"
        )
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    set_seed(42)
    if a.smoke:
        ds = TensorDataset(torch.randn(18, 3, 32, 32), torch.arange(18) % 10)
        train = DataLoader(ds, batch_size=a.batch, shuffle=True)
        val = test = DataLoader(ds, batch_size=3)
    else:
        train, val, test = build_data(a.root, a.batch, 42)
    sampler = None
    if world > 1:
        sampler = DistributedSampler(
            train.dataset,
            num_replicas=world,
            rank=rank,
            shuffle=True,
            seed=42,
            drop_last=True,
        )
        train = DataLoader(train.dataset, batch_size=a.batch, sampler=sampler)
    base = Net(8 if a.smoke else 32).to(device)
    model = (
        DDP(base, device_ids=[local_rank] if device.type == "cuda" else None)
        if world > 1
        else base
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(a.amp == "fp16" and device.type == "cuda")
    )
    dtype = torch.float16 if a.amp == "fp16" else torch.bfloat16
    log = (
        start_run("ch28-" + a.amp, dict(vars(a), world_size=world))
        if rank == 0 and not a.smoke
        else None
    )
    best = -1.0
    for epoch in range(a.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        stats = torch.zeros(3, device=device, dtype=torch.float64)
        iterator = iter(train)
        while True:
            window = list(islice(iterator, a.accum))
            if not window:
                break
            window_n = sum(len(y) for _, y in window)
            opt.zero_grad(set_to_none=True)
            for i, (x, y) in enumerate(window):
                x, y = x.to(device), y.to(device)
                sync = (
                    model.no_sync()
                    if world > 1 and i < len(window) - 1
                    else nullcontext()
                )
                with sync:
                    with torch.autocast(
                        device_type=device.type, dtype=dtype, enabled=a.amp != "off"
                    ):
                        logits = model(x)
                        summed_loss = nn.functional.cross_entropy(
                            logits, y, reduction="sum"
                        )
                        loss = summed_loss / window_n
                    scaler.scale(loss).backward()
                stats[0] += summed_loss.detach()
                stats[1] += (logits.argmax(1) == y).sum()
                stats[2] += len(y)
            # 只有整个累积窗口结束后，才反缩放、裁剪、更新和调整scale。
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
        if world > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        if rank == 0:
            va = evaluate(base, val, device)
            metrics = {
                "train/loss": float(stats[0] / stats[2]),
                "train/accuracy": float(stats[1] / stats[2]),
                "val/loss": va["loss"],
                "val/accuracy": va["accuracy"],
            }
            print(epoch + 1, metrics, flush=True)
            if log is not None:
                log.log(metrics, step=epoch + 1)
            if va["accuracy"] > best:
                best = va["accuracy"]
                torch.save(base.state_dict(), "best.pt")
        if world > 1:
            dist.barrier()
    if rank == 0:
        base.load_state_dict(
            torch.load("best.pt", map_location=device, weights_only=True)
        )
        result = evaluate(base, test, device)
        if log is not None:
            log.log({"test/" + k: v for k, v in result.items()}, step=a.epochs + 1)
            log.finish()
        if a.smoke:
            assert all(torch.isfinite(p).all() for p in base.parameters())
            print("SMOKE_OK", world, result)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

## 28.4 按设备条件运行

```bash
python main.py --smoke
python main.py --amp off --batch 16 --accum 4
python main.py --amp fp16 --batch 16 --accum 4
```

支持BF16时再运行：

```bash
python main.py --amp bf16 --batch 16 --accum 4
```

确认有两张可见加速卡并分配到当前任务后，使用：

```bash
torchrun --standalone --nproc_per_node=2 main.py --amp off --batch 16 --accum 2
```

双卡16×2×2与单卡16×4的名义有效batch都为64。它们不保证完全相同的优化轨迹，因为采样顺序、尾部处理和数值归约可能不同。先用FP32验证DDP通信和训练，再单独开启AMP，有助于定位问题。

不用加速卡也可以检查多进程流程：

```bash
torchrun --standalone --nproc_per_node=2 main.py --smoke --accum 4
```

这个命令以合成数据和CPU/Gloo运行，检查rank、采样、同步、保存和恢复，不用于报告CIFAR准确率。真实SwanLab仅rank0初始化。单进程和DDP运行会覆盖当前目录 `best.pt`；不同实验请放入不同子目录并复制本章文件。

## 28.5 观察与排障

观察训练loss是否有限、验证曲线是否正常、GPU利用率与耗时是否有改善。此前平台的硬件探针问题已通过关闭SwanLab动态监控绕开，本章不会把探针曲线作为判断AMP成功的必要条件。可用平台监控查看实际设备占用。

若DDP卡住，检查所有rank是否进入相同数量的训练循环、是否某个rank提前异常、是否只有一个进程执行了需要全体参与的collective。rank0验证期间其他rank等待barrier是有意的；本章没有分布式验证，所以不会重复统计样本。

若FP16出现溢出，GradScaler可能跳过更新；这与“模型自动修复了所有数值问题”不同。先确认FP32能训练，再查输入尺度、损失、学习率和支持情况。BF16与FP16不应只通过字符串替换就假定效果相同。

## 28.6 练习与验收

1. 在无BN无Dropout、固定同一批样本的条件下，比较一次大batch与分成两次累积的梯度，允许浮点误差。
2. 将样本数改成不能整除累积窗口的数量，确认最后短窗口仍进行更新。
3. 比较单卡累积与双卡DDP的每epoch耗时，固定有效batch和验证频率，并把通信开销纳入解释。

验收：只有rank0创建云端实验；每epoch调用set_epoch；尾窗口按真实样本数归一化；权重可直接加载至Net；FP32单卡、CPU双进程先通过，再验证平台AMP/DDP。

## 28.7 参考

1. [PyTorch AMP与梯度累积示例](https://docs.pytorch.org/docs/2.7/notes/amp_examples.html)
2. [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.7/generated/torch.nn.parallel.DistributedDataParallel.html)
3. [DistributedSampler](https://docs.pytorch.org/docs/2.7/data.html#torch.utils.data.distributed.DistributedSampler)
