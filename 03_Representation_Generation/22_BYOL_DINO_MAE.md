# 第 22 章　无显式负样本的表征学习：BYOL、DINO、MAE

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch22_byol_dino_mae`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

比较三种预训练目标：BYOL 的目标网络预测、DINO 的教师分布蒸馏、MAE 的遮挡图块重建。每种方法都完整实现一个可训练实验，最后用相同冻结线性探针评估。BYOL/DINO 使用小 CNN，DINO 仅两个全局视图、固定温度且没有论文的多裁剪和日程；MAE 使用 4×4 patch、小型 Transformer、像素 MSE。它们是机制教学配置，不能当作原论文的大规模预训练复现。

BYOL 通过在线预测器匹配 stop-gradient 的动量目标。DINO 对教师 logits 做中心化和较低温度 softmax，再让学生匹配另一视图的分布。MAE 则只把未遮挡 token 送进编码器，在解码器补上 mask token，且仅在遮挡位置计算重建损失。三者不能用同一个“loss 越低越好”标准横向比较。

## 数据与环境

使用经典 CIFAR-10 的原始 Python 数据包，不依赖 torchvision。只共享原始数据，每章下面的 `data.py` 都重新保存到当前空目录；不导入其他章节文件。数据路径默认 `/root/CxW/data/cifar10/cifar-10-batches-py`，其中有五个 `data_batch_*` 和 `test_batch`。如果尚未下载，可从 [CIFAR 官方页面](https://www.cs.toronto.edu/~kriz/cifar.html) 下载 **CIFAR-10 python version** 后解压。已有数据不要重复下载。

按类别固定划分训练 45,000 张、验证 5,000 张，原始测试 10,000 张用于最后评估。像素先除以 255；本章是否进一步变换由代码明确完成。训练集标签只在需要监督的阶段使用。验证集和测试集均不会被放进自监督预训练。

保留 SCNet 提供的 PyTorch 2.7.1，额外使用 NumPy、Pillow、SwanLab 0.10.6。首次真实训练前在终端执行 `swanlab login`。代码不保存 API Key；CPU 冒烟检查无需登录。


## 完整代码

### 文件：`data.py`

<!-- file: data.py -->
```python
from pathlib import Path
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class CIFAR(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i].copy()).float() / 255
        return x, int(self.labels[i])


def datasets(root, seed=42):
    root = Path(root)

    def read(name):
        # 只读取从 CIFAR 官方来源取得的 pickle 数据。
        with (root / name).open("rb") as f:
            obj = pickle.load(f, encoding="bytes")
        return obj[b"data"].reshape(-1, 3, 32, 32), np.array(obj[b"labels"])

    pieces = [read(f"data_batch_{i}") for i in range(1, 6)]
    x = np.concatenate([p[0] for p in pieces])
    y = np.concatenate([p[1] for p in pieces])
    rng = np.random.default_rng(seed)
    train_ids, val_ids = [], []
    for c in range(10):
        ids = rng.permutation(np.flatnonzero(y == c))
        val_ids.extend(ids[:500])
        train_ids.extend(ids[500:])
    tx, ty = read("test_batch")
    return (
        CIFAR(x[train_ids], y[train_ids]),
        CIFAR(x[val_ids], y[val_ids]),
        CIFAR(tx, ty),
    )


def loaders(root, batch=64, seed=42):
    train, val, test = datasets(root, seed)
    g = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch, shuffle=True, generator=g, num_workers=0),
        DataLoader(val, batch, shuffle=False, num_workers=0),
        DataLoader(test, batch, shuffle=False, num_workers=0),
    )


def save_grid(x, path, columns=8):
    x = x.detach().cpu().clamp(0, 1)
    n, c, h, w = x.shape
    canvas = np.zeros(
        ((n + columns - 1) // columns * h, columns * w, 3), dtype=np.uint8
    )
    for i in range(n):
        rgb = (x[i].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        if c == 1:
            rgb = np.repeat(rgb, 3, axis=2)
        row, col = divmod(i, columns)
        canvas[row * h : (row + 1) * h, col * w : (col + 1) * w] = rgb
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)
```

### 文件：`support.py`

<!-- file: support.py -->
```python
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


def augment(x):
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    crops = []
    for image in padded:
        i, j = torch.randint(0, 9, (2,)).tolist()
        crop = image[:, i : i + 32, j : j + 32]
        if torch.rand(()) < 0.5:
            crop = crop.flip(-1)
        crops.append(crop)
    x = torch.stack(crops)
    scale = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
    x = (x * scale).clamp(0, 1)
    gray = x.mean(1, keepdim=True).expand_as(x)
    use_gray = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.2
    return torch.where(use_gray, gray, x)


@torch.inference_mode()
def accuracy(encoder, head, loader, device):
    encoder.eval()
    head.eval()
    correct = 0
    seen = 0
    for x, y in loader:
        pred = head(encoder(x.to(device))).argmax(1)
        correct += (pred == y.to(device)).sum().item()
        seen += len(x)
    return correct / seen


def linear_probe(encoder, train, val, test, device, swanlab, start_step, epochs=10):
    # 预训练编码器彻底冻结；评估只训练线性层。
    encoder.eval()
    encoder.requires_grad_(False)
    with torch.no_grad():
        dim = encoder(next(iter(train))[0][:2].to(device)).shape[1]
    head = nn.Linear(dim, 10).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    best = -1.0
    for e in range(1, epochs + 1):
        head.train()
        loss_sum = 0.0
        n = 0
        for x, y in train:
            with torch.no_grad():
                h = encoder(x.to(device))
            loss = F.cross_entropy(head(h), y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(x)
            n += len(x)
        acc = accuracy(encoder, head, val, device)
        swanlab.log(
            {"probe/train_loss": loss_sum / n, "probe/val_accuracy": acc},
            step=start_step + e,
        )
        print("probe", e, loss_sum / n, acc, flush=True)
        if acc > best:
            best = acc
            torch.save(head.state_dict(), "results/probe.pth")
    head.load_state_dict(
        torch.load("results/probe.pth", map_location=device, weights_only=True)
    )
    acc = accuracy(encoder, head, test, device)
    swanlab.log({"probe/test_accuracy": acc}, step=start_step + epochs + 1)
    return acc
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
import copy
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from data import loaders
from support import Encoder, augment, linear_probe


class Student(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, dim)
        )

    def forward(self, x):
        return self.head(self.encoder(x))


class MAE(nn.Module):
    def __init__(self, mask_ratio=0.75):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.embed = nn.Linear(48, 64)
        self.pos = nn.Parameter(torch.randn(1, 64, 64) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 64))
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True), 2
        )
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True), 1
        )
        self.predict = nn.Linear(64, 48)

    def patches(self, x):
        return F.unfold(x, kernel_size=4, stride=4).transpose(1, 2)

    def forward(self, x):
        # 用于冻结后线性探针：所有 patch 可见。
        return self.encoder(self.embed(self.patches(x)) + self.pos).mean(1)

    def loss(self, x):
        patches = self.patches(x)
        b, n, _ = patches.shape
        visible = max(1, int(n * (1 - self.mask_ratio)))
        order = torch.rand(b, n, device=x.device).argsort(1)
        keep = order[:, :visible]
        tokens = self.embed(patches) + self.pos
        kept = tokens.gather(1, keep[:, :, None].expand(-1, -1, 64))
        encoded = self.encoder(kept)
        full = self.mask_token.expand(b, n, -1).clone()
        full.scatter_(1, keep[:, :, None].expand(-1, -1, 64), encoded)
        pred = self.predict(self.decoder(full + self.pos))
        mask = torch.ones(b, n, device=x.device)
        mask.scatter_(1, keep, 0.0)
        mse = (pred - patches).square().mean(-1)
        return (mse * mask).sum() / mask.sum()


@torch.no_grad()
def ema(student, teacher, m=0.99):
    for p, q in zip(student.parameters(), teacher.parameters()):
        q.mul_(m).add_(p, alpha=1 - m)
    for p, q in zip(student.buffers(), teacher.buffers()):
        q.copy_(p)


def cosine_loss(p, z):
    return (
        2 - 2 * (F.normalize(p, dim=1) * F.normalize(z.detach(), dim=1)).sum(1).mean()
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--method", choices=["byol", "dino", "mae"], default="byol")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--mask-ratio", type=float, default=0.75)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    assert 0 < a.mask_ratio < 1
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    if a.method == "mae":
        model = MAE(a.mask_ratio).to(device)
        teacher = None
        predictor = None
    else:
        model = Student().to(device)
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        predictor = nn.Sequential(
            nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 128)
        ).to(device)
    parameters = list(model.parameters())
    if a.method == "byol":
        parameters += list(predictor.parameters())
    opt = torch.optim.Adam(parameters, lr=3e-4)
    center = torch.zeros(1, 128, device=device)

    def update(x):
        model.train()
        if a.method == "mae":
            loss = model.loss(x)
        else:
            v1, v2 = augment(x), augment(x)
            s1, s2 = model(v1), model(v2)
            with torch.no_grad():
                t1, t2 = teacher(v1), teacher(v2)
            if a.method == "byol":
                loss = (
                    cosine_loss(predictor(s1), t2) + cosine_loss(predictor(s2), t1)
                ) / 2
            else:
                # 两个视图的交叉蒸馏：不拿同一视图监督自身。
                p1 = F.softmax((t1 - center) / 0.04, dim=1)
                p2 = F.softmax((t2 - center) / 0.04, dim=1)
                loss = (
                    -(
                        p1 * F.log_softmax(s2 / 0.1, dim=1)
                        + p2 * F.log_softmax(s1 / 0.1, dim=1)
                    )
                    .sum(1)
                    .mean()
                    / 2
                )
                with torch.no_grad():
                    center.mul_(0.9).add_(
                        torch.cat([t1, t2]).mean(0, keepdim=True), alpha=0.1
                    )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if teacher is not None:
            ema(model, teacher)
        return loss

    if a.smoke:
        torch.set_num_threads(1)
        loss = update(torch.rand(4, 3, 32, 32))
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert (
            torch.isfinite(loss)
            and grads
            and all(torch.isfinite(g).all() for g in grads)
        )
        print("smoke ok", a.method, float(loss.detach()))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch22-" + a.method,
        config=vars(a),
    )
    train, val, test = loaders(a.data, batch=64)
    Path("results").mkdir(exist_ok=True)
    for e in range(1, a.epochs + 1):
        total = 0.0
        n = 0
        for x, _ in train:
            loss = update(x.to(device))
            total += loss.item() * len(x)
            n += len(x)
        model.eval()
        probe_x = next(iter(val))[0].to(device)
        encoder = model if a.method == "mae" else model.encoder
        with torch.no_grad():
            spread = F.normalize(encoder(probe_x), dim=1).std(0).mean().item()
        swanlab.log({"pretrain/loss": total / n, "val/feature_std": spread}, step=e)
        print(e, total / n, spread, flush=True)
    torch.save(model.state_dict(), "results/pretrained.pth")
    encoder = model if a.method == "mae" else model.encoder
    linear_probe(encoder, train, val, test, device, swanlab, a.epochs)
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke --method byol
python main.py --smoke --method dino
python main.py --smoke --method mae
python main.py --method byol --epochs 30 --device cuda:0
# 在各自独立实验目录运行另外两种方法。
python main.py --method dino --epochs 30 --device cuda:0
python main.py --method mae --mask-ratio 0.75 --epochs 30 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 直接看每个机制对应的代码

BYOL 的在线网络输出 s，预测器输出 p；教师输出 t，无梯度。损失计算归一化向量的平方距离等价形式 `2-2*cos`。教师由 EMA 更新，不加入优化器。只复制在线网络权重而忘记冻结教师，会变成不同的训练任务。教学网络并不保证任何数据与超参数下都不会坍塌，因此仍记录归一化特征标准差。

DINO 中 `center` 是教师原始输出的滑动均值，不是训练标签的均值。教师概率温度 0.04，学生温度 0.1；这控制分布的尖锐程度。代码使用交叉视图监督，并把 center 作为固定统计量更新，避免梯度流入教师。原始 DINO 的多裁剪、最后一层归一化和 warmup 对稳定性很有价值，本章删去这些后更应关注坍塌诊断。

MAE 图像变为 `[B,64,48]`：64 个 patch，每个 patch 是 3×4×4 像素。遮挡率 0.75 时编码器只见 16 个 token。随机顺序用于选取可见位置，`scatter_` 按原索引把编码结果放回 64 个槽位；每个槽位都加入二维位置对应的学习参数。若只是在输入像素上涂黑、仍让编码器处理所有 token，那是另一种遮挡自编码器。

## 探针和坍塌诊断

`val/feature_std` 接近零提示不同图像的表征过于相似，但不能单凭一个阈值宣布训练成功或失败。结合冻结探针的验证准确率和特征相似度分布判断。MAE 低像素误差也不自动保证最佳语义表征，尤其在低分辨率小图中。

为了避免暗中微调编码器，探针函数把整个 encoder `requires_grad_(False)`，前向处于 no-grad，BN 也不更新。MAE 的探针使用所有可见 patch 的平均特征；这与预训练时随机可见 token 的输入分布有变化，但没有引入训练标签到编码器。

## 有目的地改实验

1. **MAE 遮挡比例**：`--mask-ratio 0.5`、0.75、0.9，检查可见 token 数与探针结果；过高比例可能让任务难到只学平均外观。
2. **BYOL 非对称性**：用恒等映射替换 predictor，其他配置不变；记录特征标准差，验证预测器是否在此配置下影响坍塌。
3. **DINO 中心化**：把 `center` 固定为零作为消融；观察教师概率是否长期由同一维度占优，并同时记录输出最大概率。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [BYOL 原始论文](https://arxiv.org/abs/2006.07733)
- [DINO 原始论文](https://arxiv.org/abs/2104.14294)
- [MAE 原始论文](https://arxiv.org/abs/2111.06377)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
