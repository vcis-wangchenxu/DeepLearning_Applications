# 第31章 可解释性、消融与统计：让实验结论有依据

> 阶段4 · 工程化训练与部署。本章独立训练模型并生成Grad-CAM与遮挡图。

## 31.1 本章任务

得到分类准确率之后，你还需要知道模型可能依赖哪里、失败样本有什么共性，以及一个改动的提升是否只是随机波动。本章在CIFAR-10训练CNN，对固定选择的验证图生成Grad-CAM和遮挡热图，再支持多个训练种子输出均值与样本标准差。

热图是模型局部行为的诊断工具，不是目标真实边界、因果证据或模型“理解了什么”的直接证明。类别预测正确也可能依赖背景；热图漂亮也不能代替独立测试指标。

## 31.2 Grad-CAM只求一条你关心的梯度

对目标类别c的logit，计算最后卷积特征图各通道的梯度均值[1]：

$$\alpha_k^c=\frac1{HW}\sum_{ij}\frac{\partial z_c}{\partial A^k_{ij}},\qquad M^c=ReLU\left(\sum_k\alpha_k^c A^k\right).$$

代码在8×8特征图上得到通道权重，再插值到32×32。插值增加显示像素，不会新增真实定位精度。默认目标是模型预测的类别；若想解释真实类别，传入真实标签，得到的是另一个问题的答案。

本章使用 `torch.autograd.grad` 对中间特征求导，因此不需要注册和清理hook。不能在整个Grad-CAM外包上 `no_grad` 或 `inference_mode`，否则就没有所需计算图。模型仍然应设eval，以固定评估行为。

## 31.3 用遮挡实验检查另一种证据

遮挡法把8×8区域替换成训练集均值，观察同一个目标logit变化。正值表示遮挡后分数下降，负值表示遮挡后分数上升。它依赖遮挡基线和窗口大小，遮挡产生的分布外输入也可能影响结果，因此不能把它当作绝对真相。

| 图像 | 可以回答 | 不能直接回答 |
|---|---|---|
| Grad-CAM | 当前类别得分对哪些粗粒度特征更敏感 | 像素级分割边界 |
| 遮挡图 | 局部替换对当前类别分数的影响 | 自然场景中的因果关系 |
| 混淆矩阵/错误样本 | 哪些类别和情形反复失败 | 单个模型内部的唯一解释 |

普通CAM要求特征经GAP后直接线性分类，类别权重可直接组合特征。本章网络在GAP后还有非线性隐藏层，因此使用Grad-CAM；不能把最后Linear权重直接乘前面卷积特征而忽略中间映射。

## 31.4 种子与消融如何组织

本章固定训练/验证划分为seed42；训练种子只改变模型初始化与批次顺序。多个宽度使用相同种子集合，比各自随意挑一次最好结果更容易解释。报告均值与样本标准差：

$$\bar a=\frac1n\sum_s a_s,\quad s=\sqrt{\frac{\sum_s(a_s-\bar a)^2}{n-1}}.$$

这个标准差反映当前实验协议下种子间的变化，不包含测试样本选择、域漂移或标签噪声的全部不确定性。只有一个种子时不计算样本标准差；三次实验也不足以支持很强的统计结论。

## 31.5 数据准备与完整代码

在独立目录保存下面的两个文件；`core.py`在本章完整给出，不来自任何其他章节。

```bash
mkdir -p /root/CxW/dl_ch31_01
cd /root/CxW/dl_ch31_01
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
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import Net, build_data, set_seed, fit, evaluate, start_run


def grad_cam(model, x, target=None):
    model.eval()
    x = x.detach().requires_grad_(True)
    maps = model.features(x)
    pooled = model.pool(maps).flatten(1)
    logits = model.head(torch.relu(model.hidden(pooled)))
    target = logits.argmax(1) if target is None else target
    selected = logits[torch.arange(len(x), device=x.device), target].sum()
    gradients = torch.autograd.grad(selected, maps)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * maps).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam / cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    return cam.detach(), logits.detach(), target.detach()


@torch.no_grad()
def occlusion(model, x, target, size=8):
    base = model(x).gather(1, target[:, None]).squeeze(1)
    result = torch.zeros(len(x), 1, 32, 32, device=x.device)
    for top in range(0, 32, size):
        for left in range(0, 32, size):
            masked = x.clone()
            # 标准化空间中的0对应训练集通道均值。
            masked[:, :, top : top + size, left : left + size] = 0
            score = model(masked).gather(1, target[:, None]).squeeze(1)
            result[:, :, top : top + size, left : left + size] = (base - score)[
                :, None, None, None
            ]
    return result


def save_figure(model, dataset, device, path):
    # 从有序的分层验证集里每类取一张，共8类，选取规则在看结果前固定。
    positions = [i * 500 for i in range(8)]
    items = [dataset[i] for i in positions]
    x = torch.stack([p[0] for p in items]).to(device)
    cam, logits, target = grad_cam(model, x)
    occ = occlusion(model, x, target)
    raw = (x.cpu() * dataset.std + dataset.mean).detach().clamp(0, 1)
    fig, axes = plt.subplots(len(x), 3, figsize=(8, 2 * len(x)))
    for i in range(len(x)):
        image = raw[i].permute(1, 2, 0).numpy()
        axes[i, 0].imshow(image)
        axes[i, 0].set_title(f"true={items[i][1]}, pred={int(target[i])}")
        axes[i, 1].imshow(image)
        axes[i, 1].imshow(cam[i, 0].cpu(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[i, 1].set_title("Grad-CAM")
        heat = occ[i, 0].cpu().numpy()
        bound = max(float(np.abs(heat).max()), 1e-6)
        axes[i, 2].imshow(heat, cmap="coolwarm", vmin=-bound, vmax=bound)
        axes[i, 2].set_title("Occlusion logit drop")
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.smoke:
        torch.set_num_threads(1)
        model = Net(8)
        x = torch.randn(2, 3, 32, 32)
        cam, logits, target = grad_cam(model, x)
        occ = occlusion(model, x, target)
        assert cam.shape == occ.shape == (2, 1, 32, 32)
        assert torch.isfinite(cam).all() and torch.isfinite(occ).all()
        print("SMOKE_OK", tuple(cam.shape))
        return
    out = Path("results") / f"width{a.width}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in a.seeds:
        set_seed(seed)
        train, val, test = build_data(a.root, 64, seed=42)
        train.generator.manual_seed(seed)
        log = start_run(f"ch31-width{a.width}-seed{seed}", vars(a))
        model = fit(
            Net(a.width), train, val, a.device, a.epochs, out / f"best_{seed}.pt", log
        )
        result = evaluate(model, test, a.device)
        rows.append({"seed": seed, "test_accuracy": result["accuracy"]})
        figure = out / f"cam_{seed}.png"
        save_figure(model, val.dataset, a.device, figure)
        log.log(
            {
                "test/accuracy": result["accuracy"],
                "explanations": log.Image(str(figure)),
            }
        )
        log.finish()
    with (out / "seeds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "test_accuracy"])
        writer.writeheader()
        writer.writerows(rows)
    scores = np.array([r["test_accuracy"] for r in rows])
    print("mean_accuracy", scores.mean())
    if len(scores) > 1:
        print("sample_std_across_seeds", scores.std(ddof=1))
    print("固定数据划分；种子改变初始化和训练数据顺序。")


if __name__ == "__main__":
    main()
```

## 31.6 运行

```bash
python main.py --smoke
python main.py --width 32 --seeds 42
python main.py --width 32 --seeds 41 42 43
python main.py --width 16 --seeds 41 42 43
```

先运行单种子检查图像，再固定实验方案跑多种子。正式训练在本章内从头开始，保存每个种子的权重、解释图和汇总CSV。SwanLab会上传生成的图像，可以和对应运行的验证曲线一起看。

解释样本的选取规则在观察结果前固定：每类取验证划分中的第一张，共展示8类。它方便复查，但不代表完整误差分布；正式分析还应按事先规定的规则抽取正确、错误、高置信错误和低置信样本，避免只展示支持结论的图片。

## 31.7 如何读图

Grad-CAM列显示对当前预测类别的正向支持区域；若整张热图接近0，可能是目标得分对所选层的梯度弱或主要是负贡献，归一化不会凭空创造有效解释。遮挡列使用对称色标，红色代表删除后目标logit下降，蓝色代表删除后上升。

两种图不完全一致是常见情况：梯度衡量局部变化，遮挡是有限幅度替换；空间分辨率和基线也不同。应回到样本、类别、分数以及多张图的共性，而不是选一个“更像人类直觉”的图当结论。

本章以logit而非softmax概率求梯度，避免其他类别分数通过归一化额外耦合。也可以研究概率目标，但必须清楚解释目标量已改变。

## 31.8 消融、复现与验收

1. 固定种子集合，只改width16/32，报告每个种子的成对差值、均值与标准差；不能将更大模型额外训练更久却归因于宽度。
2. 固定模型，把遮挡块大小改成4、8、16，观察分辨率与扰动强度的共同影响。
3. 对同一图片分别指定预测类别和真实类别，比较类别条件解释；先核对logit，再看图。

验收：Grad-CAM形状 `[B,1,32,32]`；热图有限且归一化范围合理；梯度计算没有被no_grad关闭；遮挡目标类别始终固定；多种子划分相同；只用验证集挑超参数，测试集用于冻结方案后的报告。

若用这些结果写论文或项目报告，还应保存依赖版本、训练配置、数据划分种子、完整失败案例与原始CSV。只留下最佳图和最高分无法支持复现。

## 31.9 参考

1. [Grad-CAM原论文](https://arxiv.org/abs/1610.02391)
2. [CAM原论文](https://arxiv.org/abs/1512.04150)
3. [PyTorch autograd.grad](https://docs.pytorch.org/docs/2.7/generated/torch.autograd.grad.html)
