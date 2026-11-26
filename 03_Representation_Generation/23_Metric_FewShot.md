# 第 23 章　度量学习与少样本分类：Siamese 和 ProtoNet

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch23_metric_fewshot`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

训练一个表征网络，在此前未见过的类别上，仅凭少数带标签的支持样本进行分类。使用 CIFAR-10 的自定义 2-way K-shot 协议：类别 0–5 训练，6–7 验证，8–9 最终测试。本章是经典数据上的机制实验，**不是标准 miniImageNet/CIFAR-FS 结果**，测试类别仅两类，结论不能外推为一般少样本性能。

ProtoNet 的每类原型是支持特征平均值 $p_c=\frac1K\sum_i f(x_{c,i})$，查询预测依据负平方欧氏距离。Siamese 分支学习同类距离小、异类距离至少接近 margin 的表征，然后也用原型完成少样本评估；这明确区分训练损失与测试决策规则。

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
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data import datasets
from support import Encoder


class MetricNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()

    def forward(self, x):
        return F.normalize(self.encoder(x), dim=1)


def pool(dataset, classes):
    return {c: np.flatnonzero(np.asarray(dataset.labels) == c) for c in classes}


def episode(dataset, pools, rng, shots, queries, device):
    classes = rng.choice(list(pools), 2, replace=False)
    support, query = [], []
    for c in classes:
        ids = rng.choice(pools[c], shots + queries, replace=False)
        support.extend(dataset[int(i)][0] for i in ids[:shots])
        query.extend(dataset[int(i)][0] for i in ids[shots:])
    sx = torch.stack(support).to(device)
    qx = torch.stack(query).to(device)
    qy = torch.arange(2, device=device).repeat_interleave(queries)
    return sx, qx, qy


def logits_from_episode(net, sx, qx, shots):
    support = net(sx).view(2, shots, -1).mean(1)
    query = net(qx)
    return -torch.cdist(query, support).square() * 10


def siamese_loss(net, sx, qx, qy, shots):
    s = net(sx)
    q = net(qx)
    sy = torch.arange(2, device=s.device).repeat_interleave(shots)
    same = (qy[:, None] == sy[None]).float()
    distance = torch.cdist(q, s)
    return (
        same * distance.square() + (1 - same) * F.relu(1 - distance).square()
    ).mean()


@torch.inference_mode()
def evaluate(net, dataset, pools, device, shots, episodes=100):
    net.eval()
    rng = np.random.default_rng(2026)
    scores = []
    for _ in range(episodes):
        sx, qx, qy = episode(dataset, pools, rng, shots, 5, device)
        scores.append(
            (logits_from_episode(net, sx, qx, shots).argmax(1) == qy)
            .float()
            .mean()
            .item()
        )
    return float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(len(scores)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--method", choices=["proto", "siamese"], default="proto")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--shots", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    net = MetricNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    if a.smoke:
        torch.set_num_threads(1)
        sx = torch.rand(2 * a.shots, 3, 32, 32)
        qx = torch.rand(10, 3, 32, 32)
        qy = torch.arange(2).repeat_interleave(5)
        loss = (
            F.cross_entropy(logits_from_episode(net, sx, qx, a.shots), qy)
            if a.method == "proto"
            else siamese_loss(net, sx, qx, qy, a.shots)
        )
        loss.backward()
        assert (
            torch.isfinite(loss)
            and torch.isfinite(net.encoder.net[0].weight.grad).all()
        )
        print("smoke ok", a.method, float(loss.detach()))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch23-" + a.method,
        config=vars(a),
    )
    train, val, test = datasets(a.data)
    # 类别互斥：训练 0..5，验证 6..7，测试 8..9。
    train_pool = pool(train, range(6))
    val_pool = pool(val, [6, 7])
    test_pool = pool(test, [8, 9])
    rng = np.random.default_rng(42)
    best = -1.0
    Path("results").mkdir(exist_ok=True)
    for step in range(1, a.episodes + 1):
        net.train()
        sx, qx, qy = episode(train, train_pool, rng, a.shots, 5, device)
        logits = logits_from_episode(net, sx, qx, a.shots)
        loss = (
            F.cross_entropy(logits, qy)
            if a.method == "proto"
            else siamese_loss(net, sx, qx, qy, a.shots)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == a.episodes:
            acc, se = evaluate(net, val, val_pool, device, a.shots)
            swanlab.log(
                {"train/loss": loss.item(), "val/accuracy": acc, "val/episode_se": se},
                step=step,
            )
            print(step, loss.item(), acc, se, flush=True)
            if acc > best:
                best = acc
                torch.save(net.state_dict(), "results/best.pth")
    net.load_state_dict(
        torch.load("results/best.pth", map_location=device, weights_only=True)
    )
    acc, se = evaluate(net, test, test_pool, device, a.shots, episodes=300)
    swanlab.log({"test/accuracy": acc, "test/episode_se": se}, step=a.episodes + 1)
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke --method proto
python main.py --smoke --method siamese
python main.py --method proto --shots 1 --episodes 3000 --device cuda:0
python main.py --method siamese --shots 1 --episodes 3000 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 一个 episode 的数据顺序

每次从训练类别中抽两个类别，每类抽 K 个支持样本和 5 个查询样本，且抽样不放回，防止同一张图同时进入支持集与查询集。支持张量 `[2K,3,32,32]` 按类别顺序拼接，因此可 reshape 为 `[2,K,D]` 求原型；查询标签是本 episode 内的 0 和 1，而非 CIFAR 的全局标签。

如果随机打乱支持图像却没有同步支持标签，直接 reshape 求原型就会混合类别。代码通过固定拼接顺序避免额外复杂性。训练、验证、测试图像和类别都分开，因此最终评估不等于给旧类再训练一个小线性头。

## 两类距离损失

网络输出 L2 归一化向量，距离范围有限。ProtoNet logits 中乘 10 相当于固定温度，可提高类别概率对距离差的敏感度；这个系数只用验证类别调整。Siamese 使用 margin=1 的对比损失，遍历当前支持和查询之间的成对距离，正负对都对表征产生梯度。

尽管 Siamese 训练函数名称不同，模型仍共享同一个编码器，并不是两套不共享权重的网络。若把其中一分支 detach，会改变梯度目标。不同 K 值可能改变原型方差，因此应该分别报告 1-shot 和 5-shot。

## 指标的统计边界

`val/episode_se` 是当前固定任务采样下 episode 准确率均值的标准误，不是跨随机种子、不同比例或不同类别集合的总体不确定性。测试 episodes 可能重复使用同一图像，不能把每个 query 当成独立总体样本计算过窄区间。正式研究应多随机种子，并使用标准固定类别划分。

仅用两类测试时，50% 是平衡随机猜测基线。类别 8 和 9 的视觉难度可能不同于其他类别；不能把本章成绩与另一类别集合直接比较。

## 有目的地改实验

1. **支持量**：`--shots 1` 与 5，保持测试查询数、episode 种子相同。原型更多支持可能更稳定，但需要用数据验证。
2. **距离度量**：把负平方欧氏距离替换为归一化原型后的余弦相似度，比较相同表征下的验证效果。不要同时更改训练损失。
3. **消除标签泄漏检查**：打印训练、验证、测试全局类别集合和支持/query 图像索引，断言类别互斥、单 episode 图像互斥。这比盲目提高训练轮数更优先。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [Prototypical Networks 原始论文](https://arxiv.org/abs/1703.05175)
- [Siamese Networks for One-shot Image Recognition](https://www.cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf)
- [CIFAR 官方数据说明](https://www.cs.toronto.edu/~kriz/cifar.html)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
