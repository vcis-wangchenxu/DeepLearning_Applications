# 第25章 优化器与学习率：把一次训练变成可比较的实验

> 阶段4 · 工程化训练与部署。本章从空目录开始；只复用已有 CIFAR-10 原始数据。

## 25.1 本章要完成什么

同一网络用 SGD、Adam、AdamW 训练，分别记录固定学习率、余弦衰减、预热加余弦的曲线。最终得到每次实验的 `history.csv`、按验证集选择的 `best.pt` 和 SwanLab 云端曲线。重点是看懂“优化配置如何改变收敛”，而不是记忆某个万能学习率。

本章的三个优化器默认值是起点，不是公平调参后的最终排名：SGD 默认学习率0.03，Adam/AdamW默认0.0003。它们的数值尺度不同，不能因为把全部优化器设置成同一个学习率就声称比较公平。合理比较应给各方法相同的调参预算，最后固定配置和种子集合。

## 25.2 只保留影响代码决策的原理

每次训练批次执行 `zero_grad → forward → loss → backward → step`。SGD沿当前梯度更新；动量保存近期方向；Adam还用逐参数二阶矩调整步幅。AdamW把权重衰减放到梯度矩估计之外[1]：

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$
$$\theta_{t+1}=(1-\eta_t\lambda)\theta_t-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

代码中的NumPy检查只做第一步更新，因此可以清楚看到偏差修正后的矩与PyTorch一致；它不是手动重写整个训练框架。梯度的生成交给autograd，优化公式用小数组独立核对。

| 现象 | 首先检查 | 可能的调整 |
|---|---|---|
| loss很快变成NaN | 输入、损失、梯度是否有限 | 降学习率，再检查数据 |
| 训练与验证都长期不改善 | 学习率与模型输出 | 对少量训练样本做过拟合检查 |
| 训练越来越好，验证变差 | 泛化差距 | 权重衰减、增强或提前选择最佳权重 |
| 预热阶段几乎没动 | 预热太长或峰值太低 | 缩短warmup或调整峰值 |

学习率按epoch设置；第一个epoch直接使用预热后的较小值，避免“第一个epoch先用峰值，之后才预热”的顺序错误。余弦末端保留峰值的1%。这里不用调度器封装，是为了让“本epoch究竟用了多少学习率”与日志一一对应。若改成PyTorch调度器，应遵守其更新顺序[2]。

## 25.3 数据准备与完整代码

在独立目录保存下面的两个文件；`core.py`在本章完整给出，不来自任何其他章节。

```bash
mkdir -p /root/CxW/dl_ch25_01
cd /root/CxW/dl_ch25_01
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
import csv
import math
from pathlib import Path
import numpy as np
import torch
from core import Net, build_data, set_seed, evaluate, train_epoch, start_run, smoke


def lr_factor(epoch, epochs, mode, warmup=5):
    if mode == "none":
        return 1.0
    warmup = min(warmup, epochs // 4) if mode == "warmup_cosine" else 0
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, epochs - warmup - 1)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))


def check_adamw():
    # float64 单步结果对照：解耦权重衰减不进入一阶/二阶矩。
    w = np.array([1.0, -2.0], dtype=np.float64)
    g = np.array([0.3, -0.4], dtype=np.float64)
    lr, decay, eps = 0.01, 0.1, 1e-8
    m, v = 0.1 * g, 0.001 * g * g
    expected = (1 - lr * decay) * w - lr * (m / (1 - 0.9)) / (
        np.sqrt(v / (1 - 0.999)) + eps
    )
    p = torch.nn.Parameter(torch.tensor(w.copy()))
    opt = torch.optim.AdamW([p], lr=lr, weight_decay=decay, eps=eps)
    p.grad = torch.tensor(g)
    opt.step()
    np.testing.assert_allclose(p.detach().numpy(), expected, rtol=1e-12)
    print("NumPy / PyTorch AdamW one-step agreement")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default="adamw")
    p.add_argument(
        "--schedule",
        choices=["none", "cosine", "warmup_cosine"],
        default="warmup_cosine",
    )
    p.add_argument("--lr", type=float)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    check_adamw()
    if a.smoke:
        smoke()
        return
    set_seed(a.seed)
    train, val, test = build_data(a.root, a.batch, a.seed)
    model = Net().to(a.device)
    lr = a.lr if a.lr is not None else (0.03 if a.optimizer == "sgd" else 3e-4)
    if a.optimizer == "sgd":
        opt = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4
        )
    elif a.optimizer == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tag = f"{a.optimizer}_{a.schedule}_seed{a.seed}"
    out = Path("results") / tag
    out.mkdir(parents=True, exist_ok=True)
    log = start_run("ch25-" + tag, dict(vars(a), base_lr=lr))
    best = -1.0
    with (out / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "lr",
                "train/loss",
                "train/accuracy",
                "val/loss",
                "val/accuracy",
            ],
        )
        writer.writeheader()
        for epoch in range(a.epochs):
            current_lr = lr * lr_factor(epoch, a.epochs, a.schedule)
            for group in opt.param_groups:
                group["lr"] = current_lr
            tr = train_epoch(model, train, opt, a.device)
            va = evaluate(model, val, a.device)
            row = {
                "epoch": epoch + 1,
                "lr": current_lr,
                **{"train/" + k: v for k, v in tr.items()},
                **{"val/" + k: v for k, v in va.items()},
            }
            writer.writerow(row)
            f.flush()
            log.log(row, step=epoch + 1)
            print(row, flush=True)
            if va["accuracy"] > best:
                best = va["accuracy"]
                torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(
        torch.load(out / "best.pt", map_location=a.device, weights_only=True)
    )
    metrics = evaluate(model, test, a.device)
    print("test", metrics)
    log.log({"test/" + k: v for k, v in metrics.items()}, step=a.epochs + 1)
    log.finish()


if __name__ == "__main__":
    main()
```

## 25.4 运行与对照顺序

```bash
python main.py --smoke
python main.py --optimizer adamw --schedule none
python main.py --optimizer adamw --schedule warmup_cosine
python main.py --optimizer sgd --schedule warmup_cosine --lr 0.03
```

先比较前两次以隔离调度变化；第三次同时改变优化器与合适的学习率，只能作为候选配置比较。学习率搜索建议在验证集上选择 `0.01/0.03/0.1` 的SGD或 `0.0001/0.0003/0.001` 的AdamW，预算相同，测试集只用于已冻结配置的最后报告。

`--smoke` 会运行NumPy/PyTorch单步对照和CNN小批次训练检查；它不读取CIFAR、不创建云端实验。实际训练时，每种配置独立重设种子、读取分层划分。若你改变 `--seed`，本章同时改变数据划分和初始化；若只想研究初始化，请把 `build_data` 的seed固定42。

## 25.5 SwanLab怎么看

同时打开 `lr`、`train/loss`、`val/loss`、`val/accuracy`。训练loss是一个epoch中不断更新模型时的样本加权均值；验证指标来自该epoch结束时固定模型，因此两者并非完全对称。记录学习率是为了确认调度发生在预期位置，而不是仅看配置名称。

如果余弦末期训练loss还快速下降，而验证准确率稳定，可以考虑延长训练；如果训练loss继续下降但验证loss上升，应优先研究泛化。某一个epoch的验证准确率波动不能证明调度器有错。最优权重按验证准确率保存，不直接使用最后epoch。

## 25.6 可操作练习与验收

1. 固定AdamW与总epoch，只改warmup长度0/2/5，观察初期loss振荡和最终验证表现；在代码 `lr_factor` 的默认参数修改。
2. 固定最佳学习率，把 `weight_decay` 改为0、0.0001、0.01；不要同时改增强。
3. 为一个候选配置跑至少3个种子，记录均值和样本标准差；不要选择其中最好的单次分数作为总体成绩。

验收：NumPy对照断言通过；学习率首尾值符合公式；训练与验证使用不同索引；`history.csv`每epoch一行；恢复最佳权重后才计算测试结果。再次运行同名配置会覆盖该目录内CSV和权重，保留实验时先更改目录名。

常见错误：把softmax后的概率送入交叉熵；忘记zero_grad；将测试准确率用于调整学习率；把Adam中的L2项与AdamW的解耦衰减当成完全等价。本章代码均直接输入logits，并给两种自适应优化器各自独立构造实例。

## 25.7 参考

1. [AdamW原论文](https://arxiv.org/abs/1711.05101)
2. [PyTorch 2.7优化器与调度器](https://docs.pytorch.org/docs/2.7/optim.html)
3. [SwanLab硬件监控设置](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
