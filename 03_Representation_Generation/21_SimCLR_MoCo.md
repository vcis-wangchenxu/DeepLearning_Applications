# 第 21 章　对比学习：SimCLR 与 MoCo 的完整小实验

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch21_simclr_moco`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

先丢开标签，用同一张 CIFAR-10 图像的两种增强视图学习表征，然后冻结编码器训练线性分类器。比较 SimCLR 的批内负样本与 MoCo 的动量教师、队列负样本。本文使用小 CNN 和单进程 GroupNorm，不复现原论文 ResNet 大批量配置或分布式 ShuffleBN。

归一化向量的相似度为 $s(q,k)=q^Tk$，温度为 $\tau$。正样本损失 $-\log\frac{\exp(s(q,k^+)/\tau)}{\sum_j\exp(s(q,k_j)/\tau)}$ 让两个视图靠近。SimCLR 需屏蔽自己与自己的相似度；MoCo 必须阻止梯度流入教师和历史队列。教师参数以 $\theta_k\leftarrow m\theta_k+(1-m)\theta_q$ 更新。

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


class ContrastModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.projector = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64)
        )

    def forward(self, x):
        return F.normalize(self.projector(self.encoder(x)), dim=1)


def simclr_loss(z1, z2, temp):
    z = torch.cat([z1, z2])
    n = len(z1)
    logits = z @ z.T / temp
    logits = logits.masked_fill(
        torch.eye(2 * n, device=z.device, dtype=torch.bool), -1e9
    )
    target = (torch.arange(2 * n, device=z.device) + n) % (2 * n)
    return F.cross_entropy(logits, target)


@torch.no_grad()
def momentum_update(online, target, momentum):
    for p, q in zip(online.parameters(), target.parameters()):
        q.mul_(momentum).add_(p, alpha=1 - momentum)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--method", choices=["simclr", "moco"], default="simclr")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--queue", type=int, default=2048)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    assert a.temperature > 0 and a.queue >= 2
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = ContrastModel().to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    queue = F.normalize(torch.randn(a.queue, 64, device=device), dim=1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)

    def step(x):
        model.train()
        v1, v2 = augment(x), augment(x)
        q = model(v1)
        if a.method == "simclr":
            loss = simclr_loss(q, model(v2), a.temperature)
            keys = None
        else:
            with torch.no_grad():
                keys = teacher(v2)
            positive = (q * keys).sum(1, keepdim=True)
            logits = (
                torch.cat([positive, q @ queue.detach().clone().T], 1) / a.temperature
            )
            loss = F.cross_entropy(
                logits, torch.zeros(len(x), device=device, dtype=torch.long)
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if keys is not None:
            momentum_update(model, teacher, 0.99)
            with torch.no_grad():
                updated = torch.cat([queue, keys])[-a.queue :]
                queue.copy_(updated)
        return loss

    if a.smoke:
        torch.set_num_threads(1)
        loss = step(torch.rand(4, 3, 32, 32))
        assert (
            torch.isfinite(loss)
            and torch.isfinite(model.projector[-1].weight.grad).all()
        )
        print("smoke ok", a.method, float(loss.detach()))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch21-" + a.method,
        config=vars(a),
    )
    train, val, test = loaders(a.data, batch=128)
    Path("results").mkdir(exist_ok=True)
    for e in range(1, a.epochs + 1):
        total = 0.0
        seen = 0
        for x, _ in train:
            loss = step(x.to(device))
            total += loss.item() * len(x)
            seen += len(x)
        swanlab.log({"pretrain/loss": total / seen}, step=e)
        print(e, total / seen, flush=True)
    torch.save(model.state_dict(), "results/pretrained.pth")
    linear_probe(model.encoder, train, val, test, device, swanlab, a.epochs)
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke --method simclr
python main.py --smoke --method moco
python main.py --method simclr --epochs 30 --device cuda:0
# 独立目录运行另一方法，保持数据划分、种子和探针预算相同。
python main.py --method moco --epochs 30 --queue 2048 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 数据增强就是任务定义

裁剪、水平翻转、亮度变化和灰度化共同定义哪些变化不应改变图像身份。代码为每张图片独立采样裁剪，两个视图分别调用增强函数。若一次生成两个完全相同的视图，训练会变成更容易但价值不同的任务。对某些应用，水平翻转可能改变标签，例如字符识别，不能照搬 CIFAR 的增强组合。

编码器输出 128 维表征，投影头输出 64 维对比向量。线性探针读取投影前的表征，因为训练对比目标和下游分类需要的信息并不完全相同。负样本可能来自同一语义类别，这正是实例对比学习的限制之一；本实验不使用标签来修正负样本。

## 两种内存机制

SimCLR 构建 `[2B,2B]` 相似度矩阵。第 i 个向量的正样本是 `(i+B) mod 2B`，对角线置为很小值，避免把自身当成正例。MoCo 的 logits 是 `[B,1+K]`，第 0 列为当前正例，其他列来自队列。队列初始随机，前几步存在预热过程。

`queue.detach().clone()` 避免随后更新队列造成 autograd 的张量版本冲突；队列写入在反向之后执行。使用 GroupNorm 意味着教师没有需要同步的 BN 运行均值；若自行改为 BatchNorm，需要同时处理缓冲区与原论文的 batch 统计问题，不能只 EMA 参数。

## 怎样读 SwanLab

不同负样本数量下对比损失的绝对数值不可直接比较，更多负样本通常改变分类难度。下游指标看 `probe/val_accuracy`，最终测试只在选好探针后执行。探针期间编码器保持 eval、禁用梯度，仅 128→10 线性层更新。若对比损失下降而探针较差，重点检查增强是否破坏内容、正样本索引是否正确、表征是否塌缩。

## 有目的地改实验

1. **温度**：设置 `--temperature 0.1`、0.2、0.5，固定负样本数和探针训练轮数。记录验证准确率与梯度是否稳定，不用最小对比损失选温度。
2. **队列容量**：MoCo 使用 512、2048、8192。检查显存和探针成绩，并理解更大队列也包含更旧的特征。
3. **增强消融**：只关闭灰度分支，其他增强不变；另一次只关闭亮度。每个修改单独运行，避免无法判断收益来源。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [SimCLR 原始论文](https://arxiv.org/abs/2002.05709)
- [MoCo 原始论文](https://arxiv.org/abs/1911.05722)
- [MoCo 官方实现](https://github.com/facebookresearch/moco)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
