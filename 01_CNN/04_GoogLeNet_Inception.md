# 第 04 章 GoogLeNet 与 Inception：并行分支、降维与辅助训练

本章实现四分支 Inception、九个模块组成的 GoogLeNet、辅助分类头，以及将 5×5 分支替换为两个 3×3 的教学变体。重点是写出可靠的多分支张量代码，并理解“训练时增加监督、推理时只用主头”的工程方式。

主体使用经典模块通道配置，输入 stem 与分类头适配 CIFAR-10；没有预训练权重、LRN 或原版 ImageNet 训练配方。`factorized` 是本章控制实验，不等价于完整 Inception-v2/v3。

## 必要原理与张量路径

Inception 的四个分支共同接收同一张特征图，然后沿通道方向拼接：1×1；1×1→3×3；1×1→5×5；3×3 池化→1×1。四个分支必须有相同的空间高宽，因此模块内部大卷积使用合适 padding，池化使用 stride=1。

1×1 卷积在每个空间位置混合通道。先把输入通道降为 $r$，再做 $K×K$ 卷积，其主要权重数为 $C_{in}r+K^2rC_{out}$。相比直接 $K^2C_{in}C_{out}$，当 $r$ 足够小时可省计算；降维过强也可能限制信息。

| 模块组 | 空间大小 | 输出通道 |
|---|---|---|
| stem | 16×16 | 192 |
| 3a、3b | 16×16 | 256、480 |
| 池化后 4a–4e | 8×8 | 512、512、512、528、832 |
| 池化后 5a、5b | 4×4 | 832、1024 |
| GAP 与线性头 | 1×1 | 十类 logits |

辅助头挂在 4a 与 4d 后，仅训练时计算。总损失 $L=L_{main}+0.3L_{aux1}+0.3L_{aux2}$，梯度可以更直接到达前面的层；准确率仍从主头计算。验证时只有主头损失，因此有辅助头的训练 loss 与验证 loss 数值不是同一个目标，不能机械比较大小。

两个 3×3 替代一个 5×5 会增加非线性与层数；是否节省参数还取决于中间通道。请直接检查本章具体配置，不要把“3×3 更小”作为无需计算的结论。

## 运行环境与数据

本章是独立项目：在空目录中按顺序保存下方文件即可，不导入其他章节文件。保留 SCNet 已适配的 PyTorch 2.7.1，使用 NumPy 与 SwanLab 0.10.6；没有 torchvision 依赖。若 SwanLab 尚未登录，在终端执行一次 `swanlab login`，不要把密钥写入代码。

数据使用 [CIFAR-10 官方 Python 版本](https://www.cs.toronto.edu/~kriz/cifar.html)。假设已经解压到 `/root/CxW/data/cifar10/cifar-10-batches-py`，目录包含 `data_batch_1` 至 `data_batch_5` 和 `test_batch`。代码直接处理原始文件，不要求已有标准化数据、缓存或任何旧模型。换路径只需传 `--data`。

将官方 50,000 张训练图片按类别固定拆分为 45,000 训练和 5,000 验证，官方 10,000 张测试图片保持独立。均值与标准差仅由训练子集计算。训练与验证统一标准化，暂不添加随机增强，以便观察网络结构的影响。该协议是教学比较设置，不是追求榜单结果的训练配方。

`data.py` 返回图像 `[B,3,32,32]`、类别 `[B]`；类别是整数 0–9。不要对类别做标准化，也不要先把 logits 变成概率再送给交叉熵。每个新章节完整保留数据代码，是为了确保从空目录也能独立运行。

## 完整代码：按顺序保存三个文件

### 文件：`data.py`

<!-- file: data.py -->
```python
import pickle
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def read_batch(path):
    # 只读取来自 CIFAR 官方的可信数据文件。
    with open(path, "rb") as f:
        item = pickle.load(f, encoding="bytes")
    x = item[b"data"].reshape(-1, 3, 32, 32)
    y = np.asarray(item[b"labels"], dtype=np.int64)
    return x, y


class Images(Dataset):
    def __init__(self, x, y, ids, mean, std):
        self.x, self.y, self.ids = x, y, np.asarray(ids)
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i = self.ids[index]
        image = torch.from_numpy(self.x[i].copy()).float() / 255
        return (image - self.mean) / self.std, int(self.y[i])


def make_loaders(root, batch_size=32, seed=42):
    root = Path(root)
    batches = [read_batch(root / f"data_batch_{i}") for i in range(1, 6)]
    x = np.concatenate([b[0] for b in batches])
    y = np.concatenate([b[1] for b in batches])
    xt, yt = read_batch(root / "test_batch")
    rng = np.random.default_rng(seed)
    train_ids, val_ids = [], []
    for label in range(10):
        ids = rng.permutation(np.flatnonzero(y == label))
        val_ids.extend(ids[:500])
        train_ids.extend(ids[500:])
    train_ids = np.asarray(train_ids)
    # 统计量只来自训练子集，每个通道独立计算。
    mean, std = [], []
    for c in range(3):
        pixels = x[train_ids, c]
        mean.append(float(pixels.mean() / 255))
        std.append(float(pixels.std() / 255))
    datasets = [
        Images(x, y, train_ids, mean, std),
        Images(x, y, val_ids, mean, std),
        Images(xt, yt, np.arange(len(yt)), mean, std),
    ]
    generator = torch.Generator().manual_seed(seed)
    loaders = [
        DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(i == 0),
            num_workers=0,
            generator=generator if i == 0 else None,
        )
        for i, ds in enumerate(datasets)
    ]
    return loaders, {"mean": mean, "std": std, "sizes": [len(ds) for ds in datasets]}
```

### 文件：`model.py`

<!-- file: model.py -->
```python
import torch
from torch import nn

VARIANTS = ["googlenet", "googlenet_aux", "factorized"]


def conv(cin, cout, kernel):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, padding=kernel // 2), nn.ReLU())


class Inception(nn.Module):
    def __init__(self, cin, c1, r3, c3, r5, c5, cp, factorized=False):
        super().__init__()
        self.b1 = conv(cin, c1, 1)
        self.b2 = nn.Sequential(conv(cin, r3, 1), conv(r3, c3, 3))
        tail = (
            nn.Sequential(conv(r5, c5, 3), conv(c5, c5, 3))
            if factorized
            else conv(r5, c5, 5)
        )
        self.b3 = nn.Sequential(conv(cin, r5, 1), tail)
        self.b4 = nn.Sequential(nn.MaxPool2d(3, 1, 1), conv(cin, cp, 1))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


class AuxHead(nn.Sequential):
    def __init__(self, cin):
        super().__init__(
            nn.AdaptiveAvgPool2d(2),
            conv(cin, 128, 1),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.7),
            nn.Linear(256, 10),
        )


class GoogLeNet(nn.Module):
    def __init__(self, auxiliary=False, factorized=False):
        super().__init__()
        self.auxiliary = auxiliary
        self.stem = nn.Sequential(
            conv(3, 64, 3), nn.MaxPool2d(2), conv(64, 64, 1), conv(64, 192, 3)
        )
        settings = [
            (192, 64, 96, 128, 16, 32, 32),
            (256, 128, 128, 192, 32, 96, 64),
            (480, 192, 96, 208, 16, 48, 64),
            (512, 160, 112, 224, 24, 64, 64),
            (512, 128, 128, 256, 24, 64, 64),
            (512, 112, 144, 288, 32, 64, 64),
            (528, 256, 160, 320, 32, 128, 128),
            (832, 256, 160, 320, 32, 128, 128),
            (832, 384, 192, 384, 48, 128, 128),
        ]
        self.blocks = nn.ModuleList(
            [Inception(*s, factorized=factorized) for s in settings]
        )
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4), nn.Linear(1024, 10)
        )
        if auxiliary:
            self.aux1, self.aux2 = AuxHead(512), AuxHead(528)

    def forward(self, x):
        x = self.stem(x)
        auxiliary = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if self.auxiliary and self.training:
                if i == 2:
                    auxiliary.append(self.aux1(x))
                if i == 5:
                    auxiliary.append(self.aux2(x))
            if i in (1, 6):
                x = self.pool(x)
        logits = self.head(x)
        return (logits, *auxiliary) if auxiliary else logits


def build_model(name, size=32):
    assert size >= 16
    return GoogLeNet(auxiliary=name == "googlenet_aux", factorized=name == "factorized")
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
import csv
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from data import make_loaders
from model import build_model, VARIANTS


def run_epoch(model, loader, device, size, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if x.shape[-1] != size:
                x = F.interpolate(
                    x, size=(size, size), mode="bilinear", align_corners=False
                )
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(x)
            logits = output[0] if isinstance(output, tuple) else output
            loss = F.cross_entropy(logits, y)
            if isinstance(output, tuple):
                loss = loss + 0.3 * sum(F.cross_entropy(aux, y) for aux in output[1:])
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            loss_sum += loss.detach().item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
        "seconds": time.perf_counter() - start,
    }


def smoke(variant, size):
    torch.set_num_threads(1)
    model = build_model(variant, size).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x, y = torch.randn(2, 3, size, size), torch.tensor([0, 1])
    output = model(x)
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 10)
    loss = F.cross_entropy(logits, y)
    if isinstance(output, tuple):
        loss = loss + 0.3 * sum(F.cross_entropy(aux, y) for aux in output[1:])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    optimizer.step()
    model.eval()
    with torch.inference_mode():
        assert torch.isfinite(model(x)).all()
    print(
        "SMOKE OK",
        variant,
        "shape",
        tuple(logits.shape),
        "parameters",
        sum(p.numel() for p in model.parameters()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    parser.add_argument("--data", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.smoke:
        smoke(args.variant, args.size)
        return
    loaders, stats = make_loaders(args.data, args.batch_size, args.seed)
    train_loader, val_loader, test_loader = loaders
    print("train/val/test", stats["sizes"], "mean/std", stats["mean"], stats["std"])
    device = torch.device(args.device)
    model = build_model(args.variant, args.size).to(device)
    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    path = Path("checkpoints") / f"{args.variant}.pt"
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name=f"ch04-{args.variant}-{'test' if args.test else 'train'}",
        config={**vars(args), **stats},
    )
    if args.test:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        assert checkpoint["size"] == args.size, "测试输入尺寸应与训练相同"
        assert checkpoint["seed"] == args.seed, "保持相同训练/验证划分"
        model.load_state_dict(checkpoint["state_dict"])
        metrics = run_epoch(model, test_loader, device, args.size)
        swanlab.log({f"test/{k}": v for k, v in metrics.items()})
        print("Test", metrics)
        swanlab.finish()
        return
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = -1.0
    with open(f"results/{args.variant}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        for epoch in range(1, args.epochs + 1):
            tr = run_epoch(model, train_loader, device, args.size, optimizer)
            va = run_epoch(model, val_loader, device, args.size)
            if va["accuracy"] > best:
                best = va["accuracy"]
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "size": args.size,
                        "variant": args.variant,
                        "seed": args.seed,
                        "stats": stats,
                    },
                    path,
                )
            swanlab.log(
                {
                    **{f"train/{k}": v for k, v in tr.items()},
                    **{f"val/{k}": v for k, v in va.items()},
                    "val/best_accuracy": best,
                },
                step=epoch,
            )
            writer.writerow(
                [epoch, tr["loss"], tr["accuracy"], va["loss"], va["accuracy"]]
            )
            f.flush()
            print(epoch, "train", tr, "val", va, flush=True)
    swanlab.finish()
    print("Best checkpoint:", path)


if __name__ == "__main__":
    main()
```

## 运行顺序

先创建目录并保存文件，再执行 Python 命令。已有同名实验文件时使用新目录。

```bash
mkdir -p /root/CxW/cnn_ch04_01
cd /root/CxW/cnn_ch04_01
# 在此目录保存上面的三个文件
python main.py --variant googlenet --smoke
python main.py --variant googlenet --epochs 1 --device cuda:0
python main.py --variant googlenet --epochs 20 --device cuda:0
python main.py --variant googlenet_aux --epochs 20 --device cuda:0
# 依据验证集选定方案后，再评估测试集
python main.py --variant googlenet --test --device cuda:0
```


## 如何阅读训练代码

`model.train()` 和 `model.eval()` 决定 BatchNorm、Dropout 等模块的行为；是否记录梯度由 `torch.set_grad_enabled` 控制，两者解决的问题不同。验证阶段两项都要正确设置。损失按实际样本数累加，最后一个不完整批次不会被当成满批次。训练准确率来自训练过程中不断变化的模型，验证准确率则来自一个固定 epoch 结束时的模型，不必要求两者始终同向变化。

每次运行只训练一种变体，以免一个脚本里残留上一种模型的优化器状态。验证准确率提高时立即保存 `state_dict` 与输入尺寸、划分种子。`--test` 单独读取最佳权重评估测试集；模型选择与改参数的过程只看验证集。重复运行同名变体会覆盖本地同名权重与 CSV；要保留多个种子，请把项目目录复制一份或先改输出文件名。

脚本关闭 SwanLab 的硬件动态探针，避开当前异构卡环境曾出现的 `gpu.0.mem.value` 范围异常；这不会关闭你主动记录的 loss、accuracy 和时间。该设置依据 [SwanLab 官方 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)，必须在 `init()` 前调用。默认连接云端，网络与登录需要在 SCNet 终端实际确认。

## 在 SwanLab 中检查什么

| 指标 | 用途 | 需要进一步检查的现象 |
|---|---|---|
| `train/loss` | 模型是否能拟合训练数据 | 持续不降：检查标签、输入范围、学习率 |
| `val/loss` | 泛化与置信度变化 | 准确率平稳但 loss 上升：错误预测变得更自信 |
| `train/accuracy`、`val/accuracy` | 识别效果与差距 | 训练提高、验证停滞：考察过拟合和数据量 |
| `val/best_accuracy` | 选模依据 | 只记录最佳值会掩盖震荡，仍需保留完整曲线 |
| `train/seconds` | 一个 epoch 的端到端耗时 | 受数据读取和标量同步影响，不等同纯算子速度 |

先在项目页面选择同一章节的实验，在相同横轴 epoch 下比较，再结合训练时间判断成本。不要把不同划分、输入分辨率、训练预算的曲线混成一个“架构排名”。本章没有预填精度结论，实际结果以你运行产生的日志为准。

## 验证与排错

先执行 `--smoke`：它使用 CPU 合成输入完成前向、交叉熵、反向、参数更新和评估模式检查，不访问数据和 SwanLab。它证明基础程序路径能执行，不代表真实数据上收敛，也不验证 SCNet 加速内核。正式训练先运行一个 epoch 检查数据、日志、权重，然后增加训练预算。

遇到 `FileNotFoundError`，检查 `--data` 是否直接指向批次所在目录；遇到设备错误，先用 `--device cpu` 区分代码问题与加速运行时问题；显存不足时减小 `--batch-size`，保持其他实验条件不变。训练 loss 出现 NaN 应先检查输入是否有限，再将学习率减小，不要用忽略 NaN 的办法继续训练。测试前务必使用相同的 `--size` 与 `--seed`。

验收标准是：数据划分数量正确；loss 与梯度有限；至少能在少量训练样本上看到拟合；SwanLab 有训练和验证曲线；最佳权重能被新的进程加载；测试成绩在确定方案后单独记录。只看到 `SMOKE OK` 还没有完成本章真实实验。

## 本章应用实验

### 实验 A：辅助头是否改善主任务

比较 `googlenet` 与 `googlenet_aux`，看主头验证准确率和达到同等效果所需 epoch。辅助头增加训练计算，但评估模式不执行它们。不要把含辅助损失的训练 loss 与无辅助模型的训练 loss 直接排序。

### 实验 B：分解卷积的实际收益

运行 `factorized`。比较参数量、epoch 时间、最佳验证准确率。该变体保留原有 1×1 降维，只有 5×5 分支末端被替换。分解后可能减少部分成本，但更长的算子链也可能增加实际调度开销。

### 实验 C：查清拼接顺序

用两张合成图像单独调用第一个 `Inception(192,64,96,128,16,32,32)`，确认输出通道 `64+128+32+32=256`。把某一分支 padding 改成 0，再观察报错中是哪一个空间维不一致，随后恢复。这个实验帮助你把拼接报错映射到具体分支。

### 常见误区

`torch.cat(...,dim=1)` 拼接通道，会增加通道数；`x+y` 逐元素相加，要求完全相同形状，二者不能互换。辅助输出仅在训练时是 tuple，测试路径必须调用 `eval()`；本章训练脚本已经分别处理两种返回类型。

## 参考资料

- [GoogLeNet 原始论文](https://arxiv.org/abs/1409.4842)
- [PyTorch GoogLeNet 实现](https://github.com/pytorch/vision/blob/v0.22.0/torchvision/models/googlenet.py)
- [Inception 卷积分解论文](https://arxiv.org/abs/1512.00567)
