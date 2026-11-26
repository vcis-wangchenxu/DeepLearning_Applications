# 第26章 数据增强与正则化：MixUp、CutMix和标签平滑

> 阶段4 · 工程化训练与部署。完整项目独立于其他章节。

## 26.1 本章任务

对CIFAR-10训练同一小型CNN，比较无增强、随机裁剪翻转、MixUp和CutMix，并额外控制标签平滑。完成后，你应能看懂为什么增强后的训练准确率可能下降，而未经增强的验证准确率反而提高。

本章增强只作用于训练批次。验证和测试始终保留原始32×32图像，使用仅由训练划分计算的均值和标准差。改变训练输入之后仍然使用相同的验证协议，才有可解释的比较。

## 26.2 从标签看懂增强

普通图像分类的标签是一个类别索引。MixUp对两张图和它们的标签做同一个凸组合[1]：

$$\tilde x=\lambda x_i+(1-\lambda)x_j,\quad \mathcal L=\lambda CE(z,y_i)+(1-\lambda)CE(z,y_j).$$

代码不必生成one-hot标签；两个交叉熵的加权和就是同一个目标。`alpha`控制Beta分布，不是直接指定每次都混合多少；样本间的标签混合比例与图像混合比例必须相同。

CutMix把一块真实图像区域粘贴到另一张图上，标签按区域面积分配[2]。采样的矩形可能超出边界，所以必须用**实际裁剪面积**重算系数：

$$\lambda_{\mathrm{actual}}=1-\frac{(y_2-y_1)(x_2-x_1)}{HW}.$$

标签平滑使用类别分布 `(1-ε)one_hot(y)+ε/K`。它降低把全部概率推到单个标签上的压力，但不是修复错误标注的方法。代码直接使用 `cross_entropy(..., label_smoothing=ε)`；若同时使用MixUp，两种软化会叠加，应单独消融，不预设“越多越好”。

| 参数或张量 | 含义 |
|---|---|
| `x` | `[B,3,32,32]`，标准化图像 |
| `ya`,`yb` | `[B]`，混合前后两组类别 |
| `lam` | 本批次使用的主图比例 |
| `logits` | `[B,10]`，直接传给交叉熵 |
| `mixed_accuracy` | 对两个标签的加权命中率，不等同普通训练准确率 |

随机裁剪使用反射填充，在标准化空间中进行仍然一致；每张图独立取裁剪位置和翻转。MixUp/CutMix的配对发生在批次内部，最后一批不足64也能够处理。批次只有1张时配对退化为自身，因此不适合用batch=1研究混合增强。

## 26.3 数据准备与完整代码

在独立目录保存下面的两个文件；`core.py`在本章完整给出，不来自任何其他章节。

```bash
mkdir -p /root/CxW/dl_ch26_01
cd /root/CxW/dl_ch26_01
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
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from core import Net, build_data, set_seed, evaluate, start_run


def augment(x, y, mode, alpha):
    if mode == "plain":
        return x, y, y, 1.0
    # 标准化之后做反射填充；每张图独立采样裁剪位置和翻转。
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    crops = []
    for item in padded:
        top, left = torch.randint(0, 9, (2,)).tolist()
        crops.append(item[:, top : top + 32, left : left + 32])
    x = torch.stack(crops)
    mask = torch.rand(len(x), device=x.device) < 0.5
    x[mask] = x[mask].flip(-1)
    if mode == "basic":
        return x, y, y, 1.0
    permutation = torch.randperm(len(x), device=x.device)
    lam = float(np.random.beta(alpha, alpha))
    if mode == "mixup":
        return lam * x + (1 - lam) * x[permutation], y, y[permutation], lam
    h, w = x.shape[-2:]
    cut_h, cut_w = int(h * np.sqrt(1 - lam)), int(w * np.sqrt(1 - lam))
    cy, cx = np.random.randint(h), np.random.randint(w)
    y1, y2 = max(0, cy - cut_h // 2), min(h, cy + (cut_h + 1) // 2)
    x1, x2 = max(0, cx - cut_w // 2), min(w, cx + (cut_w + 1) // 2)
    mixed = x.clone()
    mixed[:, :, y1:y2, x1:x2] = x[permutation, :, y1:y2, x1:x2]
    actual_lam = 1 - (y2 - y1) * (x2 - x1) / (h * w)
    return mixed, y, y[permutation], actual_lam


def objective(model, x, y, mode, alpha, smoothing):
    mixed, ya, yb, lam = augment(x, y, mode, alpha)
    logits = model(mixed)
    loss = lam * F.cross_entropy(logits, ya, label_smoothing=smoothing)
    loss += (1 - lam) * F.cross_entropy(logits, yb, label_smoothing=smoothing)
    score = lam * (logits.argmax(1) == ya).float().sum()
    score += (1 - lam) * (logits.argmax(1) == yb).float().sum()
    return loss, score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--mode", choices=["plain", "basic", "mixup", "cutmix"], default="mixup"
    )
    p.add_argument("--alpha", type=float, default=0.4)
    p.add_argument("--smoothing", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    set_seed(a.seed)
    if a.smoke:
        torch.set_num_threads(1)
        model = Net(8)
        for mode in ["plain", "basic", "mixup", "cutmix"]:
            model.zero_grad(set_to_none=True)
            loss, _ = objective(
                model, torch.randn(4, 3, 32, 32), torch.arange(4), mode, 0.4, 0.1
            )
            loss.backward()
            assert torch.isfinite(loss)
            assert all(torch.isfinite(p.grad).all() for p in model.parameters())
            print(mode, float(loss.detach()))
        print("SMOKE_OK")
        return
    assert a.alpha > 0 and 0 <= a.smoothing < 1
    train, val, test = build_data(a.root, 64, a.seed)
    model = Net().to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    out = Path("results") / f"{a.mode}_smooth{a.smoothing}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log = start_run("ch26-" + out.name, vars(a))
    best = -1.0
    for epoch in range(1, a.epochs + 1):
        model.train()
        total, score, n = 0.0, 0.0, 0
        for x, y in train:
            x, y = x.to(a.device), y.to(a.device)
            opt.zero_grad(set_to_none=True)
            loss, correct = objective(model, x, y, a.mode, a.alpha, a.smoothing)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            score += correct.item()
            n += len(y)
        va = evaluate(model, val, a.device)
        metrics = {
            "train/loss": total / n,
            "train/mixed_accuracy": score / n,
            "val/loss": va["loss"],
            "val/accuracy": va["accuracy"],
        }
        log.log(metrics, step=epoch)
        print(epoch, metrics, flush=True)
        if va["accuracy"] > best:
            best = va["accuracy"]
            torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(
        torch.load(out / "best.pt", map_location=a.device, weights_only=True)
    )
    log.log(
        {"test/" + k: v for k, v in evaluate(model, test, a.device).items()},
        step=a.epochs + 1,
    )
    log.finish()


if __name__ == "__main__":
    main()
```

## 26.4 运行实验

```bash
python main.py --smoke
python main.py --mode plain
python main.py --mode basic
python main.py --mode mixup --alpha 0.4
python main.py --mode cutmix --alpha 1.0
python main.py --mode basic --smoothing 0.1
```

前三个主要对照先只改变增强机制，标签平滑保持0；最后单独测试平滑。MixUp和CutMix都以裁剪翻转为基础，所以其合适的基线是basic。不同配置会写入不同结果子目录，重复同一配置和种子会覆盖权重。

## 26.5 读图与验证

SwanLab观察 `train/loss`、`train/mixed_accuracy`、`val/loss`、`val/accuracy`。含平滑的训练loss与不含平滑的验证loss不是同一个数学目标，数值高低不能直接拿来判断过拟合程度；优先看相同验证协议下的指标。

当MixUp使图像很难辨认时，训练命中率下降是合理现象。不要为了让训练准确率“看起来漂亮”而关闭混合标签。若验证也长期不改善，先调小alpha或减少混合使用频率，再检查增强图像是否破坏了任务语义。CIFAR分类允许水平翻转的教学假设，不适用于所有文本识别、医学方向判别或地理方位任务。

CPU检查会对四种模式分别计算loss和梯度；正式结果必须来自完整数据训练。需要直观看增强图像时，在标准化之后还原 `image*std+mean` 再绘图，直接显示标准化张量会造成色彩误解。

## 26.6 练习与验收

1. 把MixUp的alpha设置为0.1、0.4、1.0，保持相同种子；记录泛化与训练置信度变化。
2. 只对50%的训练批次使用混合，其余用basic。可在 `objective` 调用前用一个随机数选择mode；验证路径保持不变。
3. 调整CutMix边界，使矩形经常跨越图像边缘，手工检查重算的lambda与实际面积一致。

验收：训练、验证、测试数量仍为45,000/5,000/10,000；混合后的图像形状与dtype不变；lambda落在[0,1]；CutMix图像与标签使用同一个排列；保存权重依据验证结果；测试输入没有任何随机增强。

故障排查：若报标签dtype错误，目标应为long类别索引；若loss异常小，检查是否对整个batch又多除了一次；若模型不收敛，先用basic把基础训练跑通，不要同时叠加多种新正则化。

## 26.7 参考

1. [MixUp原论文](https://arxiv.org/abs/1710.09412)
2. [CutMix原论文](https://arxiv.org/abs/1905.04899)
3. [PyTorch 2.7 CrossEntropyLoss](https://docs.pytorch.org/docs/2.7/generated/torch.nn.CrossEntropyLoss.html)
