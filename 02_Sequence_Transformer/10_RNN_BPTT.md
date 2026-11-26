# 第 10 章 RNN 与 BPTT：把图像当作一条序列

本章把 CIFAR-10 图片从上到下拆成32个行向量，用手写循环状态完成分类，并用一个可独立运行的 NumPy 小程序检查时间反向传播。这样既保留经典真实数据，又能直接观察“时间步”与张量维度的对应关系。

RNN 在此不是最适合图像分类的结构；我们故意改变数据表示来学习序列接口与状态传递。主实验有完整训练与验证，而 NumPy 小例子只验证导数。不要将其性能与 CNN 的差异解释成 RNN 对所有应用都更差。

## 必要原理与张量路径

一张图片 `[3,32,32]` 换位后表示为 `[32,96]`，每行包含三通道的32个像素。一个 batch 是 `[B,T,D]=[B,32,96]`。循环公式为 $h_t=\tanh(W_xx_t+W_hh_{t-1}+b)$，共享参数跨32步反复使用。

`rnn_last` 用最后隐状态分类，要求末尾表示保留整张图的关键信息；`rnn_mean` 将所有隐状态平均再分类，降低对最后一步的依赖，也改变了信息聚合方式。它们保持相同参数量，但不是完全相同的计算目标。

BPTT 将循环按时间展开。最后损失通过每一步的状态依赖反向传到之前的状态，同时每次使用同一权重产生的梯度相加。若在循环里对 `hidden` 调用 `detach()`，就会截断跨时间步的梯度；本章不这样做。

链式乘积可能使梯度幅度快速缩小或变大。正交初始化为循环权重提供一个温和起点，梯度范数裁剪限制一次更新中梯度的总幅度，但二者都不能完全解决长期记忆问题。后续门控结构提供了更细的状态更新机制。

| 对象 | 形状 | 生命周期 |
|---|---|---|
| 输入序列 | B×32×96 | 一个batch |
| 隐状态 | B×128 | 在当前图片的行之间传递 |
| 所有状态 | B×32×128 | 平均池化时使用 |
| 分类分数 | B×10 | 与图像类别比较 |

每张图片开始时状态清零。把上一批图片的最后状态带入下一批会混入无关样本，除非任务明确设计了连续流与对齐的状态管理。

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

VARIANTS = ["rnn_last", "rnn_mean"]


class RowRNN(nn.Module):
    def __init__(self, mean_pool=False, hidden=128):
        super().__init__()
        self.x_proj = nn.Linear(96, hidden)
        self.h_proj = nn.Linear(hidden, hidden, bias=False)
        self.head = nn.Linear(hidden, 10)
        self.hidden = hidden
        self.mean_pool = mean_pool
        nn.init.orthogonal_(self.h_proj.weight)

    def forward(self, images):
        # 图像每一行作为时间步：32步，每步3×32=96维。
        rows = images.permute(0, 2, 1, 3).flatten(2)
        hidden = images.new_zeros(len(images), self.hidden)
        outputs = []
        for t in range(rows.size(1)):
            hidden = torch.tanh(self.x_proj(rows[:, t]) + self.h_proj(hidden))
            outputs.append(hidden)
        sequence = torch.stack(outputs, dim=1)
        feature = sequence.mean(1) if self.mean_pool else hidden
        return self.head(feature)


def build_model(name, size=32):
    assert size == 32, "每步输入固定为3×32"
    return RowRNN(mean_pool=name == "rnn_mean")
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
        experiment_name=f"ch10-{args.variant}-{'test' if args.test else 'train'}",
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
mkdir -p /root/CxW/cnn_ch10_01
cd /root/CxW/cnn_ch10_01
# 在此目录保存上面的三个文件
python main.py --variant rnn_last --smoke
python main.py --variant rnn_last --epochs 1 --device cuda:0
python main.py --variant rnn_last --epochs 20 --device cuda:0
python main.py --variant rnn_mean --epochs 20 --device cuda:0
# 依据验证集选定方案后，再评估测试集
python main.py --variant rnn_last --test --device cuda:0
```

## 小型 NumPy 核心验证

正式应用仍然是上面的 CIFAR 行序列分类。下面的四步小序列仅用于核对 BPTT 链式求导，不作为真实任务训练成绩。每个时间步共享同一个权重，所以梯度必须在时间轴上累加，不能只保留最后一步。

### 文件：`numpy_bptt.py`

<!-- file: numpy_bptt.py -->
```python
import numpy as np

rng = np.random.default_rng(7)
x = rng.normal(size=(4, 3))
target = rng.normal(size=2)
weights = {
    "x": rng.normal(scale=0.1, size=(3, 5)),
    "h": rng.normal(scale=0.1, size=(5, 5)),
    "o": rng.normal(scale=0.1, size=(5, 2)),
}


def forward(w):
    states = [np.zeros(5)]
    for xt in x:
        states.append(np.tanh(xt @ w["x"] + states[-1] @ w["h"]))
    error = states[-1] @ w["o"] - target
    return 0.5 * np.sum(error**2), states, error


def backward(w):
    loss, states, error = forward(w)
    grads = {key: np.zeros_like(value) for key, value in w.items()}
    grads["o"] = np.outer(states[-1], error)
    dh = error @ w["o"].T
    for t in range(len(x) - 1, -1, -1):
        da = dh * (1 - states[t + 1] ** 2)
        grads["x"] += np.outer(x[t], da)
        grads["h"] += np.outer(states[t], da)
        dh = da @ w["h"].T
    return loss, grads


loss, analytic = backward(weights)
maximum = 0.0
for key, value in weights.items():
    for index in np.ndindex(value.shape):
        original = value[index]
        value[index] = original + 1e-6
        upper = forward(weights)[0]
        value[index] = original - 1e-6
        lower = forward(weights)[0]
        value[index] = original
        numerical = (upper - lower) / 2e-6
        maximum = max(maximum, abs(numerical - analytic[key][index]))
assert maximum < 1e-6
print("NumPy BPTT gradient check passed; max absolute error =", maximum)
```

保存后运行 `python numpy_bptt.py`，有限差分与手工梯度应在给定阈值内一致。这里用简单平方误差，使注意力集中在循环梯度，而不是交叉熵推导。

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

### 实验 A：最后状态与平均状态

分别训练 `rnn_last` 与 `rnn_mean`，比较训练速度和验证效果。若平均聚合更好，可能说明末尾状态存在信息瓶颈，也可能只是适合当前图像标签；不能据此认定所有序列任务都该平均池化。

### 实验 B：时间顺序

在 `rows` 构造后加入 `rows = rows.flip(1)`，保持训练与测试都使用相同方向，观察从下到上读取的差异。进一步固定一个随机行置换，只改变行顺序，不改变训练/验证的对应关系。CNN 的局部先验被破坏后，行序列结构对任务的影响会更明显。

### 实验 C：记忆容量与裁剪

把 hidden 从128改为64或256，用独立目录保留结果。随后固定容量，仅改变 `clip_grad_norm_` 的阈值，例如1和5。若移除裁剪后不稳定，应先记录梯度范数再判断，不能只根据一次偶然NaN归因。

### 验收重点

说清楚每张图有多少时间步、每步含多少值；能够解释为什么共享权重的梯度要跨步求和；NumPy梯度检查通过；真实分类训练出现可解释的loss与验证曲线。

## 参考资料

- [PyTorch RNN 接口](https://docs.pytorch.org/docs/2.7/generated/torch.nn.RNN.html)
- [经典循环网络语言模型代码与资料](https://github.com/karpathy/char-rnn)
- [循环网络训练困难研究](https://arxiv.org/abs/1211.5063)
