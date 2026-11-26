# 第 16 章 Swin Transformer：局部窗口与层次化视觉表示

本章手写窗口划分与复原、相对位置偏置、shifted-window mask、patch merging，并训练层次化分类器。你将学会在不用全局注意力矩阵的情况下让相邻窗口交换信息。

默认Mini明确使用更小维度与深度；`swin_tiny`保留Tiny的通道、头数和 `[2,2,6,2]` 重复数，但patch改为2、window改为4以适配CIFAR。本代码省略随机深度与复杂增强，只支持32/64输入，没有任意尺寸padding，不能直接加载官方Swin权重。

## 必要原理与张量路径

将 `[B,H,W,C]` 划分为不重叠的M×M窗口，得到 `[B×nW,M²,C]`；每个窗口独立计算self-attention，再复原空间位置。固定窗口大小时，注意力主要成本与图像面积近似线性，而不是全局token数平方。

仅使用固定窗口会限制跨窗口交流。相邻block交替采用普通窗口和向左上移动半个窗口的划分，使原来分属不同窗口的邻域能够相遇。代码通过循环roll实现移动，但roll会把图像边缘绕到另一侧，因此需要mask禁止这些不真实的边缘相连。

mask给移位后不属于同一有效区域的token对填负无穷。它与自回归因果mask目的不同：Swin仍然允许读取完整图像，不是在时间上禁止未来；这里只修正循环位移造成的错误相邻关系。

相对位置偏置根据窗口内两个token的行列差查表。窗口M时共有 `(2M−1)²` 种相对位移，每个head各有偏置参数。它不是绝对位置embedding；同一相对关系在不同窗口共享偏置。

PatchMerging取相邻2×2的四组特征拼成4C，经LayerNorm与Linear投影到2C。因此空间减半、通道翻倍。32输入经patch2后16×16，再为8×8、4×4、2×2。最后一个stage窗口覆盖整个2×2特征，代码自动停止shift。

| 部件 | 解决的问题 |
|---|---|
| 局部窗口 | 限制注意力矩阵规模 |
| shift与mask | 建立合法的跨窗口联系 |
| 相对位置偏置 | 给局部几何关系可学习的权重 |
| patch merging | 构造层次化多尺度特征 |

这些机制共同作用；把Mini与Tiny直接比较，无法单独归因于其中某一个组件。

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

VARIANTS = ["swin_mini", "swin_mini_no_shift", "swin_tiny"]


def partition(x, window):
    b, h, w, c = x.shape
    return (
        x.reshape(b, h // window, window, w // window, window, c)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(-1, window * window, c)
    )


def reverse(windows, window, height, width):
    b = windows.shape[0] // ((height // window) * (width // window))
    return (
        windows.reshape(b, height // window, width // window, window, window, -1)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(b, height, width, -1)
    )


class WindowAttention(nn.Module):
    def __init__(self, dim, heads, window):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.window = heads, window
        self.qkv = nn.Linear(dim, 3 * dim)
        self.projection = nn.Linear(dim, dim)
        self.bias = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        coordinates = torch.stack(
            torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")
        ).flatten(1)
        relative = coordinates[:, :, None] - coordinates[:, None, :]
        relative = relative.permute(1, 2, 0) + window - 1
        index = relative[:, :, 0] * (2 * window - 1) + relative[:, :, 1]
        self.register_buffer("relative_index", index)
        nn.init.trunc_normal_(self.bias, std=0.02)

    def forward(self, x, mask=None):
        batch_windows, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(
            batch_windows, tokens, 3, self.heads, dim // self.heads
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q * (dim // self.heads) ** -0.5) @ k.transpose(-2, -1)
        bias = (
            self.bias[self.relative_index.reshape(-1)]
            .reshape(tokens, tokens, self.heads)
            .permute(2, 0, 1)
        )
        scores = scores + bias.unsqueeze(0)
        if mask is not None:
            count = mask.shape[0]
            scores = scores.reshape(-1, count, self.heads, tokens, tokens)
            scores = scores.masked_fill(mask[None, :, None, :, :], float("-inf"))
            scores = scores.reshape(batch_windows, self.heads, tokens, tokens)
        values = (
            (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch_windows, tokens, dim)
        )
        return self.projection(values)


class SwinBlock(nn.Module):
    def __init__(self, dim, heads, resolution, shifted, window=4):
        super().__init__()
        self.resolution = resolution
        self.window = min(window, resolution)
        self.shift = self.window // 2 if shifted and resolution > self.window else 0
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = WindowAttention(dim, heads, self.window)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )
        mask = None
        if self.shift:
            regions = torch.zeros(1, resolution, resolution, 1)
            slices = (
                slice(0, -self.window),
                slice(-self.window, -self.shift),
                slice(-self.shift, None),
            )
            count = 0
            for ys in slices:
                for xs in slices:
                    regions[:, ys, xs, :] = count
                    count += 1
            labels = partition(regions, self.window).squeeze(-1)
            mask = labels.unsqueeze(1) != labels.unsqueeze(2)
        self.register_buffer("mask", mask)

    def forward(self, x):
        h, w = x.shape[1:3]
        assert h == w == self.resolution
        y = self.norm1(x)
        if self.shift:
            y = torch.roll(y, shifts=(-self.shift, -self.shift), dims=(1, 2))
        y = reverse(
            self.attention(partition(y, self.window), self.mask), self.window, h, w
        )
        if self.shift:
            y = torch.roll(y, shifts=(self.shift, self.shift), dims=(1, 2))
        x = x + y
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        joined = torch.cat(
            [x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]],
            dim=-1,
        )
        return self.reduction(self.norm(joined))


class Swin(nn.Module):
    def __init__(self, size=32, tiny=False, shift=True):
        super().__init__()
        dims = [96, 192, 384, 768] if tiny else [32, 64, 128, 256]
        heads = [3, 6, 12, 24] if tiny else [2, 4, 8, 16]
        depths = [2, 2, 6, 2] if tiny else [2, 2, 4, 2]
        self.patch = nn.Conv2d(3, dims[0], 2, stride=2)
        self.patch_norm = nn.LayerNorm(dims[0])
        blocks, resolution = [], size // 2
        for stage, (dim, head, depth) in enumerate(zip(dims, heads, depths)):
            if stage > 0:
                blocks.append(PatchMerging(dims[stage - 1]))
                resolution //= 2
            for i in range(depth):
                blocks.append(SwinBlock(dim, head, resolution, shift and i % 2 == 1))
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.LayerNorm(dims[-1])
        self.head = nn.Linear(dims[-1], 10)

    def forward(self, x):
        x = self.patch_norm(self.patch(x).permute(0, 2, 3, 1))
        x = self.norm(self.blocks(x)).mean((1, 2))
        return self.head(x)


def build_model(name, size=32):
    assert size in (32, 64), "教学实现采用可整除的固定尺寸"
    return Swin(size, tiny=name == "swin_tiny", shift=name != "swin_mini_no_shift")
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
            logits = model(x)
            loss = F.cross_entropy(logits, y)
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
    logits = model(x)
    assert logits.shape == (2, 10)
    loss = F.cross_entropy(logits, y)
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
        experiment_name=f"ch16-{args.variant}-{'test' if args.test else 'train'}",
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
mkdir -p /root/CxW/cnn_ch16_01
cd /root/CxW/cnn_ch16_01
# 在此目录保存上面的三个文件
python main.py --variant swin_mini --smoke
python main.py --variant swin_mini --epochs 1 --device cuda:0
python main.py --variant swin_mini --epochs 20 --device cuda:0
python main.py --variant swin_mini_no_shift --epochs 20 --device cuda:0
# 依据验证集选定方案后，再评估测试集
python main.py --variant swin_mini --test --device cuda:0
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

### 实验 A：shift是否提供帮助

比较 `swin_mini` 与 `swin_mini_no_shift`，保持其余配置不变。无shift版本仍然会通过patch merging产生跨区域信息交换，所以不能把它描述为“整个网络各窗口永不交流”。实验研究的是交替移位窗口在此结构中的增量作用。

### 实验 B：窗口划分可逆性

创建 `[2,8,8,16]` 的有序张量，对其执行 `partition(x,4)` 再 `reverse(...,4,8,8)`，结果应逐元素完全一致。这个检查在训练前就能完成，能够快速定位permute维度写错导致的空间乱序。

### 实验 C：检查mask的意义

查看一个16×16特征、window4、shift2的mask。每个query至少应保留自己这个合法key，不能出现整行都为True。临时关闭mask也能运行，但会把左右或上下边缘错误连接；仅“程序不报错”并不说明实现正确。

### 实验 D：Mini到Tiny

确认Mini收敛后运行Tiny，比较参数、验证曲线和时间。若更大模型未改善，先检查训练预算和正则化，不能把CIFAR短训练结果等同于原论文的大规模训练结论。

### 用于密集预测

每个stage保留二维结构，可作为检测或分割的多尺度骨干。在接任务头之前，显式记录各stage的stride与通道。把最终GAP向量用于像素预测会丢失空间位置，需要保留池化前的特征。

## 参考资料

- [Swin 原始论文](https://arxiv.org/abs/2103.14030)
- [Swin 官方代码](https://github.com/microsoft/Swin-Transformer)
- [PyTorch Swin 参考实现](https://github.com/pytorch/vision/blob/v0.22.0/torchvision/models/swin_transformer.py)
