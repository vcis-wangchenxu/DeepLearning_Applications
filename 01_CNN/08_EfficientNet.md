# 第 08 章 EfficientNet：深度、宽度、分辨率一起扩展

本章实现 B0/B1/B2 的 MBConv 主体、逐层随机深度，以及 EfficientNetV2-S 的 Fused-MBConv 与 MBConv 组合。你将学习怎样把“模型更大”拆成深度、宽度、分辨率三个可观察的实验变量。

所有模型改为适合 CIFAR 的 stride=1 stem、十类输出，默认输入32。B1/B2保留对应通道与重复数缩放，但默认不使用原论文的大输入，因此应称为 CIFAR 适配结构。V2-S保持六个 stage 的重复数；没有实现架构搜索、渐进分辨率训练或完整 ImageNet 配方。

## 必要原理与张量路径

复合缩放写作 $d=\alpha^\phi,w=\beta^\phi,r=\gamma^\phi$，主要卷积成本粗略随 $dw^2r^2$ 变化。因此只增加通道很快就会变贵；只增加深度也可能缺少更丰富的通道表示。公式是设计近似，实际网络包含取整、不同算子与不同 stage。

| 变体 | 宽度倍率 | 深度倍率 | 本章默认分辨率 |
|---|---|---|---|
| B0 | 1.0 | 1.0 | 32 |
| B1 | 1.0 | 1.1 | 32 |
| B2 | 1.1 | 1.2 | 32 |

通道按 8 对齐，每个 stage 的重复次数向上取整。因此 B1 深度乘 1.1 不表示每个 stage “增加0.1层”。你可以打印实际模型，数清每种 block 的数量。

MBConv 与倒残差类似：升维、depthwise、SE、线性投影；这里用 SiLU，SE squeeze 宽度根据扩展前输入通道计算。随机深度在可跳连块上按样本随机丢弃整个残差分支，存活时除以存活概率保持期望尺度；它不是对每个像素独立的 Dropout。验证时不丢弃。

Fused-MBConv 用一个普通空间卷积融合原来的升维与 depthwise 操作，再投影。算术上未必更少，却可能更适合某些硬件。V2-S 前三个 stage 使用 fused，后三个使用 MBConv。是否更快应以 SCNet 实测为准。

将 CIFAR 从32插值到40只改变采样密度，不会产生新的真实细节。因此分辨率实验验证的是网络与插值输入的交互，不能当作真实高分辨率数据的效果证明。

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
import math
import torch
from torch import nn

VARIANTS = [
    "efficientnet_b0",
    "efficientnet_b1",
    "efficientnet_b2",
    "efficientnet_v2_s",
]


def divisible(v):
    n = max(8, int(v + 4) // 8 * 8)
    return n + 8 if n < 0.9 * v else n


def conv(cin, cout, kernel=1, stride=1, groups=1, activation=True):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        nn.SiLU() if activation else nn.Identity(),
    )


class StochasticDepth(nn.Module):
    def __init__(self, probability):
        super().__init__()
        self.p = probability

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        keep = 1 - self.p
        mask = (torch.rand((x.shape[0], 1, 1, 1), device=x.device) < keep).to(x.dtype)
        return x * mask / keep


class SE(nn.Module):
    def __init__(self, expanded, squeezed):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(expanded, squeezed, 1),
            nn.SiLU(),
            nn.Conv2d(squeezed, expanded, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


class MBConv(nn.Module):
    def __init__(self, cin, cout, expansion, kernel, stride, drop, fused=False):
        super().__init__()
        hidden = divisible(cin * expansion)
        layers = []
        if fused:
            if expansion == 1:
                layers.append(conv(cin, cout, kernel, stride))
            else:
                layers.extend(
                    [
                        conv(cin, hidden, kernel, stride),
                        conv(hidden, cout, activation=False),
                    ]
                )
        else:
            if hidden != cin:
                layers.append(conv(cin, hidden))
            layers.extend(
                [
                    conv(hidden, hidden, kernel, stride, hidden),
                    SE(hidden, max(1, cin // 4)),
                    conv(hidden, cout, activation=False),
                ]
            )
        self.net = nn.Sequential(*layers)
        self.drop = StochasticDepth(drop)
        self.residual = stride == 1 and cin == cout

    def forward(self, x):
        y = self.net(x)
        return x + self.drop(y) if self.residual else y


class EfficientNet(nn.Module):
    def __init__(self, width=1.0, depth=1.0, dropout=0.2, v2=False):
        super().__init__()
        # 每行: 扩展倍率、核、输出通道、次数、首块stride、是否fused。
        config = [
            (1, 3, 16, 1, 1, False),
            (6, 3, 24, 2, 2, False),
            (6, 5, 40, 2, 2, False),
            (6, 3, 80, 3, 2, False),
            (6, 5, 112, 3, 1, False),
            (6, 5, 192, 4, 2, False),
            (6, 3, 320, 1, 1, False),
        ]
        if v2:
            config = [
                (1, 3, 24, 2, 1, True),
                (4, 3, 48, 4, 2, True),
                (4, 3, 64, 4, 2, True),
                (4, 3, 128, 6, 2, False),
                (6, 3, 160, 9, 1, False),
                (6, 3, 256, 15, 2, False),
            ]
        cin = divisible((24 if v2 else 32) * width)
        layers = [conv(3, cin, 3, 1)]
        total = sum(math.ceil(repeats * depth) for _, _, _, repeats, _, _ in config)
        index = 0
        for expansion, kernel, channels, repeats, stride, fused in config:
            cout = divisible(channels * width)
            for i in range(math.ceil(repeats * depth)):
                layers.append(
                    MBConv(
                        cin,
                        cout,
                        expansion,
                        kernel,
                        stride if i == 0 else 1,
                        0.2 * index / total,
                        fused,
                    )
                )
                cin = cout
                index += 1
        last = 1280 if v2 else divisible(1280 * width)
        layers.append(conv(cin, last))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(last, 10),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, size=32):
    configs = {
        "efficientnet_b0": (1.0, 1.0, 0.2, False),
        "efficientnet_b1": (1.0, 1.1, 0.2, False),
        "efficientnet_b2": (1.1, 1.2, 0.3, False),
        "efficientnet_v2_s": (1.0, 1.0, 0.2, True),
    }
    return EfficientNet(*configs[name])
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
        experiment_name=f"ch08-{args.variant}-{'test' if args.test else 'train'}",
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
mkdir -p /root/CxW/cnn_ch08_01
cd /root/CxW/cnn_ch08_01
# 在此目录保存上面的三个文件
python main.py --variant efficientnet_b0 --smoke
python main.py --variant efficientnet_b0 --epochs 1 --device cuda:0
python main.py --variant efficientnet_b0 --epochs 20 --device cuda:0
python main.py --variant efficientnet_b1 --epochs 20 --device cuda:0
# 依据验证集选定方案后，再评估测试集
python main.py --variant efficientnet_b0 --test --device cuda:0
```

额外分辨率实验命令：

```bash
python main.py --variant efficientnet_b0 --size 40 --epochs 20 --device cuda:0
python main.py --variant efficientnet_b0 --size 40 --test --device cuda:0
```

请在新的项目目录执行这一组，防止覆盖 size=32 的权重与 CSV。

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

### 实验 A：先固定输入比较容量

固定 `--size 32`，比较 B0、B1、B2。记录参数、训练时间和验证准确率。此时主要比较深度、宽度与 dropout 的组合；如果要更严格隔离容量，先把各变体 dropout 改成同一值，再做第二组实验。

### 实验 B：单独改变分辨率

同一个 B0 分别用 `--size 32` 与 `--size 40`，后者通过双线性插值实现。先改 checkpoint 与 CSV 命名或使用独立目录，避免覆盖。训练和测试需要同一个 `--size`，checkpoint 会检查尺寸。比较 epoch 时间时保持 batch size 相同。

### 实验 C：随机深度开关

把 MBConv 创建时的 `0.2 * index / total` 改为 `0.0`，重新训练 B0。看训练拟合和验证泛化是否变化。不要在同一次训练中来回改开关，也不要在 `eval()` 模式下寻找随机丢弃现象。

### 实验 D：V2-S 的现实成本

运行 `efficientnet_v2_s`，注意它不是“比B0肯定更小”的替代品。比较不同整网时包含宽度、深度与算子混合的差异；要只研究 fused，可以复制同一输入输出规模的两个块做独立计时。

## 参考资料

- [EfficientNet 原始论文](https://arxiv.org/abs/1905.11946)
- [EfficientNetV2 原始论文](https://arxiv.org/abs/2104.00298)
- [PyTorch EfficientNet 结构与配置](https://github.com/pytorch/vision/blob/v0.22.0/torchvision/models/efficientnet.py)
- [随机深度论文](https://arxiv.org/abs/1603.09382)
