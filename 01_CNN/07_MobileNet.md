# 第 07 章 MobileNet V1/V2/V3：轻量网络的实际取舍

本章用纯 PyTorch 实现 MobileNet V1、V2、V2 半宽、V3-Small，理解深度可分离卷积、倒残差、线性瓶颈、SE 与 Hardswish。应用问题是：当参数、计算和设备时间都有限时，怎样选择一个足够准确的模型。

模型保留对应主体配置，stem stride 改为 1、输出改为十类，适配 CIFAR。没有网络架构搜索过程、移动端专用推理库或预训练。代码用 PyTorch 默认初始化；因此与其他教材版本的自定义初始化实验不应直接混排。

## 必要原理与张量路径

普通卷积权重约为 $K^2C_{in}C_{out}$。Depthwise 让每个输入通道独立处理空间，权重为 $K^2C_{in}$；随后 Pointwise 1×1 混合通道，权重为 $C_{in}C_{out}$。同一空间大小下主要乘加量比值为 $1/C_{out}+1/K^2$。这解释理论计算节省，但实际速度还取决于硬件对分组卷积的支持、访存和算子调度。

V2 的块先升维、再做 depthwise、最后线性投影回窄通道。末端不加非线性激活，避免在窄表示上额外截断信息；投影后仍有 BN，因此“线性瓶颈”不是删除所有处理。只有 stride=1 且输入输出通道相同才加跳连。

V3 在若干块中加入 SE：全局平均池化得到通道摘要，再产生 `[B,C,1,1]` 门值与原特征相乘。Hardswish 为 $x\operatorname{ReLU6}(x+3)/6$，是分段构造的激活。SE 的缩放不改变张量形状，但会引入额外小网络与乘法。

| 变体 | 主改动 | 主要实验问题 |
|---|---|---|
| V1 | depthwise + pointwise | 算术减少能否转化成设备速度 |
| V2 | expansion + linear projection | 更强块结构的成本与效果 |
| V2 0.5 | 多数通道乘 0.5 并取整 | 精度损失是否能接受 |
| V3-Small | SE、Hardswish、专门配置 | 小模型整体设计的表现 |

半宽 V2 的末端仍保持 1280 通道，且各层按 8 对齐，所以参数量不会严格按四分之一缩放。V3 与 V2 同时改变很多因素，比较整网不能单独证明 SE 的贡献。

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
from torch import nn

VARIANTS = ["mobilenetv1", "mobilenetv2", "mobilenetv2_w05", "mobilenetv3_small"]


def divisible(value, divisor=8):
    rounded = max(divisor, int(value + divisor / 2) // divisor * divisor)
    return rounded + divisor if rounded < 0.9 * value else rounded


def cba(cin, cout, kernel=3, stride=1, groups=1, act=nn.ReLU6):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
        act(),
    )


class SE(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = divisible(channels / 4)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(),
            nn.Conv2d(hidden, channels, 1),
            nn.Hardsigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class InvertedResidual(nn.Module):
    def __init__(self, cin, hidden, cout, kernel=3, stride=1, se=False, act=nn.ReLU6):
        super().__init__()
        layers = []
        if hidden != cin:
            layers.append(cba(cin, hidden, 1, act=act))
        layers.append(cba(hidden, hidden, kernel, stride, hidden, act))
        if se:
            layers.append(SE(hidden))
        layers.append(cba(hidden, cout, 1, act=nn.Identity))
        self.net = nn.Sequential(*layers)
        self.residual = stride == 1 and cin == cout

    def forward(self, x):
        y = self.net(x)
        return x + y if self.residual else y


class MobileNet(nn.Module):
    def __init__(self, version="v2", width=1.0):
        super().__init__()
        if version == "v1":
            layers = [cba(3, 32, act=nn.ReLU)]
            cin = 32
            schedule = [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2)]
            schedule += [(512, 1)] * 5 + [(1024, 2), (1024, 1)]
            for cout, stride in schedule:
                layers.extend(
                    [
                        cba(cin, cin, 3, stride, cin, nn.ReLU),
                        cba(cin, cout, 1, act=nn.ReLU),
                    ]
                )
                cin = cout
            self.head = nn.Linear(cin, 10)
        elif version == "v2":
            cin = divisible(32 * width)
            layers = [cba(3, cin)]
            for t, cout, repeats, stride in [
                (1, 16, 1, 1),
                (6, 24, 2, 2),
                (6, 32, 3, 2),
                (6, 64, 4, 2),
                (6, 96, 3, 1),
                (6, 160, 3, 2),
                (6, 320, 1, 1),
            ]:
                cout = divisible(cout * width)
                for i in range(repeats):
                    layers.append(
                        InvertedResidual(
                            cin, cin * t, cout, stride=stride if i == 0 else 1
                        )
                    )
                    cin = cout
            last = divisible(1280 * max(1.0, width))
            layers.append(cba(cin, last, 1))
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(last, 10))
        else:
            cin, layers = 16, [cba(3, 16, act=nn.Hardswish)]
            relu, hs = nn.ReLU, nn.Hardswish
            schedule = [
                (3, 16, 16, True, relu, 2),
                (3, 72, 24, False, relu, 2),
                (3, 88, 24, False, relu, 1),
                (5, 96, 40, True, hs, 2),
                (5, 240, 40, True, hs, 1),
                (5, 240, 40, True, hs, 1),
                (5, 120, 48, True, hs, 1),
                (5, 144, 48, True, hs, 1),
                (5, 288, 96, True, hs, 2),
                (5, 576, 96, True, hs, 1),
                (5, 576, 96, True, hs, 1),
            ]
            for k, hidden, cout, se, act, stride in schedule:
                layers.append(InvertedResidual(cin, hidden, cout, k, stride, se, act))
                cin = cout
            layers.append(cba(96, 576, 1, act=nn.Hardswish))
            self.head = nn.Sequential(
                nn.Linear(576, 1024),
                nn.Hardswish(),
                nn.Dropout(0.2),
                nn.Linear(1024, 10),
            )
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


def build_model(name, size=32):
    configs = {
        "mobilenetv1": ("v1", 1.0),
        "mobilenetv2": ("v2", 1.0),
        "mobilenetv2_w05": ("v2", 0.5),
        "mobilenetv3_small": ("v3", 1.0),
    }
    return MobileNet(*configs[name])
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
        experiment_name=f"ch07-{args.variant}-{'test' if args.test else 'train'}",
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
mkdir -p /root/CxW/cnn_ch07_01
cd /root/CxW/cnn_ch07_01
# 在此目录保存上面的三个文件
python main.py --variant mobilenetv1 --smoke
python main.py --variant mobilenetv1 --epochs 1 --device cuda:0
python main.py --variant mobilenetv1 --epochs 20 --device cuda:0
python main.py --variant mobilenetv2 --epochs 20 --device cuda:0
# 依据验证集选定方案后，再评估测试集
python main.py --variant mobilenetv1 --test --device cuda:0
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

### 实验 A：宽度倍率

先比较 `mobilenetv2` 与 `mobilenetv2_w05`，用相同输入、训练轮数与划分。记录验证准确率、参数量、epoch 耗时。宽度缩小时容量与优化过程都会变化，可在相同配置完成后再单独调整学习率。

### 实验 B：depthwise 在你的卡上是否快

创建两个同输入输出尺寸的块：普通 `Conv2d(64,128,3,padding=1)`；`Conv2d(64,64,3,padding=1,groups=64)` 接 `Conv2d(64,128,1)`。在 `eval()` 和 `inference_mode()` 下预热后重复前向，CUDA 兼容设备计时边界要 `torch.cuda.synchronize()`。分别测 batch=1 和 batch=32，避免把一个批次吞吐量当作单图延迟。

### 实验 C：V3 的 SE 消融

在 V3 配置中将所有 `se=True` 对应项改为 False，重新从随机权重训练，并使用新输出目录保存。改变了模型容量与门控结构，需要同时记录参数。不要只在训练好的模型推理时临时删 SE 后就称为完整的结构消融。

### 应用判断

若轻量模型算术更少却更慢，先检查操作实现和批次大小，再考虑后续部署优化。设备上的真实延迟比架构名称更有决策价值；BW 加速卡上的排序也不能自动代表手机 CPU 的排序。

## 参考资料

- [MobileNet V1](https://arxiv.org/abs/1704.04861)
- [MobileNet V2](https://arxiv.org/abs/1801.04381)
- [MobileNet V3](https://arxiv.org/abs/1905.02244)
- [PyTorch MobileNet V3 结构](https://github.com/pytorch/vision/blob/v0.22.0/torchvision/models/mobilenetv3.py)
