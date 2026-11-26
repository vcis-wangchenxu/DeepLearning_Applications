# 第 15 章 ViT 与 DeiT：图像分块与教师蒸馏

本章用4×4图像patch训练小型ViT，再在本章独立训练一个CNN教师，让带蒸馏token的学生同时学习真实标签和教师预测。所有权重从本章数据训练获得，没有依赖前面CNN章节的checkpoint。

ViT使用128维、4层、4头，是CIFAR教学规模；DeiT部分实现硬标签蒸馏token机制，没有复现官方大模型、数据增强和训练配方。教师也只是本章的小CNN，不是论文采用的大型预训练教师。因此这里考察方法是否有效，不预设蒸馏一定提高精度。

## 必要原理与张量路径

32×32图像按4×4分块得到64个patch。`Conv2d(3,D,4,stride=4)`同时完成切块与线性投影，得到 `[B,D,8,8]`，展平为 `[B,64,D]`。前面添加CLS token，并加可学习位置编码，送入Transformer encoder。

CLS token不是图像块，而是参与注意力计算的可学习汇总位置。分类头读取最后一层CLS表示。DeiT式学生再增加一个distillation token与对应分类头；两个token共享同一encoder，但接受不同监督。

硬蒸馏损失为 $L=0.5\,CE(z_{cls},y)+0.5\,CE(z_{dist},\arg\max z_{teacher})$。教师在eval与no_grad下运行，权重冻结；学生两个头都更新。推理时取两个头的logits平均，然后再argmax。不要把教师预测当成验证或测试的真实标签。

| 模型 | token数 | 输出 |
|---|---|---|
| ViT | 65 | 一个分类头 |
| 蒸馏学生 | 66 | 训练两个头，测试平均 |
| CNN教师 | 不使用patch token | 十类分数 |

减少patch尺寸会增加token数量，并让注意力矩阵以token数平方增长。例如从4×4改成2×2，图像token从64变256，注意力矩阵约增长16倍，虽然位置分辨率更细。必须同时考虑计算和训练数据规模。

本章训练时没有随机图像增强，teacher和student看到相同标准化输入。将来加入增强时，应明确教师与学生分别读取哪个视图，并确保变换不会破坏标签语义。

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

VARIANTS = ["vit", "teacher", "deit"]


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        layers, cin = [], 3
        for cout in [64, 128, 256]:
            layers.extend(
                [
                    nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                    nn.BatchNorm2d(cout),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            cin = cout
        self.net = nn.Sequential(
            *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)


class SmallViT(nn.Module):
    def __init__(self, size=32, distilled=False, dim=128, patch=4):
        super().__init__()
        assert size % patch == 0
        self.distilled = distilled
        self.patch = nn.Conv2d(3, dim, patch, stride=patch)
        special = 2 if distilled else 1
        self.tokens = nn.Parameter(torch.zeros(1, special, dim))
        self.position = nn.Parameter(
            torch.zeros(1, (size // patch) ** 2 + special, dim)
        )
        layer = nn.TransformerEncoderLayer(
            dim,
            4,
            4 * dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, 4, norm=nn.LayerNorm(dim), enable_nested_tensor=False
        )
        self.classifier = nn.Linear(dim, 10)
        self.distill_head = nn.Linear(dim, 10) if distilled else None
        nn.init.normal_(self.tokens, std=0.02)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, x):
        patches = self.patch(x).flatten(2).transpose(1, 2)
        sequence = torch.cat([self.tokens.expand(len(x), -1, -1), patches], dim=1)
        features = self.encoder(sequence + self.position)
        cls_logits = self.classifier(features[:, 0])
        if not self.distilled:
            return cls_logits
        distill_logits = self.distill_head(features[:, 1])
        return (
            (cls_logits, distill_logits)
            if self.training
            else (cls_logits + distill_logits) / 2
        )


def build_model(name, size=32):
    if name == "teacher":
        return Teacher()
    return SmallViT(size, distilled=name == "deit")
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


def run_epoch(model, loader, device, size, optimizer=None, teacher=None):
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
            if isinstance(output, tuple):
                assert teacher is not None, "蒸馏训练需要本章已训练的teacher"
                with torch.no_grad():
                    teacher.eval()
                    hard_labels = teacher(x).argmax(1)
                logits = (output[0] + output[1]) / 2
                loss = 0.5 * F.cross_entropy(output[0], y) + 0.5 * F.cross_entropy(
                    output[1], hard_labels
                )
            else:
                logits = output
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
    output = model(x)
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 10)
    loss = F.cross_entropy(logits, y)
    if isinstance(output, tuple):
        loss = loss + F.cross_entropy(output[1], y)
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
    teacher = None
    if args.variant == "deit" and not args.test:
        teacher = build_model("teacher", args.size).to(device)
        teacher_saved = torch.load(
            "checkpoints/teacher.pt", map_location="cpu", weights_only=True
        )
        assert teacher_saved["size"] == args.size and teacher_saved["seed"] == args.seed
        teacher.load_state_dict(teacher_saved["state_dict"])
        teacher.eval()
        teacher.requires_grad_(False)
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name=f"ch15-{args.variant}-{'test' if args.test else 'train'}",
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
            tr = run_epoch(model, train_loader, device, args.size, optimizer, teacher)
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
mkdir -p /root/CxW/cnn_ch15_01
cd /root/CxW/cnn_ch15_01
# 在此目录保存上面的三个文件
python main.py --variant vit --smoke
python main.py --variant vit --epochs 1 --device cuda:0
python main.py --variant vit --epochs 20 --device cuda:0
python main.py --variant teacher --epochs 20 --device cuda:0
# 依据验证集选定方案后，再评估测试集
python main.py --variant vit --test --device cuda:0
```

完整蒸馏顺序如下。三个训练进程都在本章目录执行，teacher文件由第一条命令生成。

```bash
python main.py --variant teacher --epochs 20 --device cuda:0
python main.py --variant vit --epochs 20 --device cuda:0
python main.py --variant deit --epochs 20 --device cuda:0
python main.py --variant deit --test --device cuda:0
```

`deit --test`只需要学生权重，不需要在推理时加载教师。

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

### 实验 A：先评估教师

先训练 `teacher`，确认它的验证准确率和泛化差距。一个尚未学会任务的教师不适合用来验证蒸馏收益。教师的最佳权重只使用训练与验证数据决定，不需要查看测试成绩后再调学生。

### 实验 B：同规模ViT与蒸馏学生

训练 `vit`，再运行 `deit`。学生训练前会读取本章 `checkpoints/teacher.pt`，缺少文件时先完成教师训练。比较最佳验证准确率、训练成本与教师质量。蒸馏学生多一个token与头；它并不保证能超过教师或基础ViT。

### 实验 C：patch大小

在 `SmallViT` 中把patch从4改成8，使用新的项目目录重新训练。token从64降为16，计算明显减小，但局部信息被更粗地压缩。不要拿不同patch模型直接加载同一state_dict，因为位置表与patch卷积shape都改变了。

### 指标解读

蒸馏训练loss包含教师标签监督，验证loss则对平均logits使用真实标签，数值定义不同，不能机械比较。准确率统一用平均logits计算，便于观察最终推理行为。Smoke对两个头检查梯度，只检验程序路径，不用未训练教师得出蒸馏结论。

## 参考资料

- [ViT 原始论文](https://arxiv.org/abs/2010.11929)
- [DeiT 原始论文](https://arxiv.org/abs/2012.12877)
- [DeiT 官方代码](https://github.com/facebookresearch/deit)
- [PyTorch TransformerEncoder](https://docs.pytorch.org/docs/2.7/generated/torch.nn.TransformerEncoder.html)
