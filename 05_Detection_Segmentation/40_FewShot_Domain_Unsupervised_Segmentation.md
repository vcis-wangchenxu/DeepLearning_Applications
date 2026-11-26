# 第 40 章　少样本、跨域与无监督分割：先把数据协议做对

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch40_fewshot_domain_unsupervised_segmentation`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章的两个完整实验

**实验 A：支持集条件的少样本分割。** 用 VOC 类别 1–10 的图像训练原型分割器，11–15 验证，16–20 做最后的保留类别评估。支持集与查询集用不同图像，前景和背景分别求原型，再给查询像素分类。另加“支持图是彩色、查询图转灰度”的可控外观偏移测试。

**实验 B：完全不读取训练 mask 的像素聚类网络。** 两个只改变颜色的对齐视图之间最大化聚类分布互信息，最后用置换不变的 ARI 做描述性评价。此模型不是监督分割器，也不能自动给聚类 ID 命名为 VOC 类别。

这里的灰度变化是合成外观偏移，不是完整跨传感器/跨城市/遥感跨域基准；原型分割没有 PANet 的反向原型对齐，像素聚类也不是 STEGO 等大型表征蒸馏模型。明确这些边界后，实验才能支持可靠的结论。

## 数据与环境

使用经典 PASCAL VOC 2012 语义分割数据。由 [VOC2012 官方页面](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/index.html) 获取 `VOCtrainval_11-May-2012.tar`，解压到 `/root/CxW/data`，根目录为 `/root/CxW/data/VOCdevkit/VOC2012`。需要 `JPEGImages`、`SegmentationClass`、`ImageSets/Segmentation/train.txt` 与 `val.txt`，不要误用检测任务的 Main 划分。

索引 PNG 的 0 是背景，1–20 是目标类，255 是 void。读取时保留索引，不能把 mask 转为 RGB；缩放 mask 必须最近邻。训练用官方 train，验证用官方 val；最终报告是开发验证结果，未声称访问没有公开标签的官方测试集。

本章从空目录开始，使用本章 `data.py`、`model.py`、`main.py`。保留平台 PyTorch 2.7.1，依赖 NumPy、Pillow、SwanLab，不需要 torchvision。默认 128×128、小 CNN/Transformer 从零训练，便于阅读和跑通；不与高分辨率预训练论文成绩直接比较。首次云端训练前运行 `swanlab login`。


## 完整代码

### 文件：`data.py`

<!-- file: data.py -->
```python
from pathlib import Path
import numpy as np
from PIL import Image
import torch


class EpisodePool:
    def __init__(self, root, split, classes, forbidden=(), size=128):
        self.root = Path(root)
        self.size = size
        self.pool = {c: [] for c in classes}
        names = (
            (self.root / "ImageSets/Segmentation" / f"{split}.txt").read_text().split()
        )
        for name in names:
            mask = np.array(Image.open(self.root / "SegmentationClass" / f"{name}.png"))
            present = set(np.unique(mask).tolist())
            if present.intersection(forbidden):
                continue
            small = np.array(
                Image.fromarray(mask).resize((size, size), Image.Resampling.NEAREST)
            )
            visible = set(np.unique(small).tolist())
            for c in classes:
                if c in visible:
                    self.pool[c].append(name)
        self.pool = {c: ids for c, ids in self.pool.items() if len(ids) >= 2}
        if not self.pool:
            raise ValueError("no classes with two eligible images")
        print(
            split, "eligible classes/counts", {c: len(v) for c, v in self.pool.items()}
        )

    def read(self, name, c):
        image = Image.open(self.root / "JPEGImages" / f"{name}.jpg").convert("RGB")
        mask = Image.open(self.root / "SegmentationClass" / f"{name}.png")
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        raw = np.array(mask.resize((self.size, self.size), Image.Resampling.NEAREST))
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        target = torch.from_numpy((raw == c).astype(np.int64))
        target[torch.from_numpy(raw == 255)] = 255
        return x, target

    def sample(self, rng, device):
        c = int(rng.choice(list(self.pool)))
        names = rng.choice(self.pool[c], 2, replace=False)
        support, smask = self.read(str(names[0]), c)
        query, qmask = self.read(str(names[1]), c)
        return (
            support[None].to(device),
            smask[None].to(device),
            query[None].to(device),
            qmask[None].to(device),
        )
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
from data import EpisodePool


class ProtoSegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
        )

    def forward(self, support, smask, query):
        sf = self.encoder(support)
        qf = F.normalize(self.encoder(query), dim=1)
        prototypes = []
        for c in [0, 1]:
            weights = F.interpolate(
                (smask == c).float()[:, None], size=sf.shape[-2:], mode="area"
            )
            prototype = (sf * weights).sum((2, 3)) / weights.sum((2, 3)).clamp_min(1e-6)
            prototypes.append(F.normalize(prototype, dim=1))
        p = torch.stack(prototypes, 1)
        logits = 10 * torch.einsum("bkc,bchw->bkhw", p, qf)
        return F.interpolate(
            logits, size=query.shape[-2:], mode="bilinear", align_corners=False
        )


def transform_domain(x, domain):
    return x.mean(1, keepdim=True).expand_as(x) if domain == "gray" else x


@torch.inference_mode()
def evaluate(model, pool, device, domain, episodes=100):
    model.eval()
    rng = np.random.default_rng(123)
    scores = []
    for _ in range(episodes):
        support, smask, query, qmask = pool.sample(rng, device)
        pred = model(support, smask, transform_domain(query, domain)).argmax(1)
        valid = qmask != 255
        intersection = ((pred == 1) & (qmask == 1) & valid).sum()
        union = (((pred == 1) | (qmask == 1)) & valid).sum()
        if union > 0:
            scores.append(float(intersection / union))
    return float(np.mean(scores))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/VOCdevkit/VOC2012")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--domain", choices=["color", "gray"], default="color")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = ProtoSegmenter().to(device)
    if a.smoke:
        torch.set_num_threads(1)
        x = torch.rand(2, 3, 64, 64)
        y = torch.zeros(2, 64, 64, dtype=torch.long)
        y[:, 16:48, 16:48] = 1
        loss = F.cross_entropy(model(x, y, torch.rand_like(x)), y)
        loss.backward()
        assert (
            torch.isfinite(loss) and torch.isfinite(model.encoder[0].weight.grad).all()
        )
        print("smoke ok", float(loss.detach()))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch40-fewshot-" + a.domain,
        config=vars(a),
    )
    train = EpisodePool(a.data, "train", range(1, 11), forbidden=range(11, 21))
    val = EpisodePool(a.data, "train", range(11, 16), forbidden=range(16, 21))
    test = EpisodePool(a.data, "val", range(16, 21))
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(42)
    Path("results").mkdir(exist_ok=True)
    best = -1.0
    for step in range(1, a.episodes + 1):
        model.train()
        support, smask, query, qmask = train.sample(rng, device)
        logits = model(support, smask, query)
        loss = F.cross_entropy(logits, qmask, ignore_index=255, reduction="sum") / (
            qmask != 255
        ).sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == a.episodes:
            score = evaluate(model, val, device, a.domain)
            swanlab.log(
                {"train/loss": loss.item(), "val/foreground_iou": score}, step=step
            )
            print(step, loss.item(), score, flush=True)
            if score > best:
                best = score
                torch.save(model.state_dict(), "results/best.pth")
    model.load_state_dict(
        torch.load("results/best.pth", map_location=device, weights_only=True)
    )
    score = evaluate(model, test, device, a.domain, episodes=300)
    swanlab.log({"heldout/foreground_iou": score}, step=a.episodes + 1)
    swanlab.finish()


if __name__ == "__main__":
    main()
```

### 文件：`unsupervised.py`

<!-- file: unsupervised.py -->
```python
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


class ImagesOnly(Dataset):
    def __init__(self, root, split, labels=False):
        self.root = Path(root)
        self.labels = labels
        self.names = (
            (self.root / "ImageSets/Segmentation" / f"{split}.txt").read_text().split()
        )

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        rgb = (
            Image.open(self.root / "JPEGImages" / f"{name}.jpg")
            .convert("RGB")
            .resize((128, 128), Image.Resampling.BILINEAR)
        )
        x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
        if not self.labels:
            return x
        mask = Image.open(self.root / "SegmentationClass" / f"{name}.png").resize(
            (128, 128), Image.Resampling.NEAREST
        )
        return x, torch.from_numpy(np.array(mask, dtype=np.int64))


class ClusterNet(nn.Module):
    def __init__(self, clusters=21):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, clusters, 1),
        )

    def forward(self, x):
        return self.net(x).softmax(1)


def view(x):
    brightness = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
    return (x * brightness + torch.randn_like(x) * 0.03).clamp(0, 1)


def information_loss(a, b):
    k = a.shape[1]
    aa = a.permute(0, 2, 3, 1).reshape(-1, k)
    bb = b.permute(0, 2, 3, 1).reshape(-1, k)
    joint = aa.T @ bb
    joint = (joint + joint.T) / 2
    joint = joint / joint.sum().clamp_min(1e-8)
    marginal_a = joint.sum(1, keepdim=True)
    marginal_b = joint.sum(0, keepdim=True)
    mi = (
        joint
        * (
            joint.clamp_min(1e-8).log()
            - marginal_a.clamp_min(1e-8).log()
            - marginal_b.clamp_min(1e-8).log()
        )
    ).sum()
    smooth = (a[:, :, 1:] - a[:, :, :-1]).abs().mean() + (
        a[:, :, :, 1:] - a[:, :, :, :-1]
    ).abs().mean()
    return -mi + 0.01 * smooth


def adjusted_rand(pred, target, k):
    keep = target != 255
    p = pred[keep].cpu()
    y = target[keep].cpu()
    table = torch.bincount(y * k + p, minlength=21 * k).reshape(21, k).double()
    n = table.sum()
    if n < 2:
        return float("nan")
    pair = lambda z: (z * (z - 1) / 2).sum()
    a = pair(table.sum(0))
    b = pair(table.sum(1))
    expected = a * b / (n * (n - 1) / 2)
    denominator = (a + b) / 2 - expected
    if abs(float(denominator)) < 1e-12:
        return 1.0
    return float((pair(table) - expected) / denominator)


@torch.inference_mode()
def evaluate(model, loader, device, clusters):
    model.eval()
    scores = []
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        scores.extend(adjusted_rand(p, t, clusters) for p, t in zip(pred, y))
    return float(np.nanmean(scores))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/VOCdevkit/VOC2012")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--clusters", type=int, default=21)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = ClusterNet(a.clusters).to(device)
    if a.smoke:
        torch.set_num_threads(1)
        x = torch.rand(2, 3, 32, 32)
        loss = information_loss(model(view(x)), model(view(x)))
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.net[0].weight.grad).all()
        y = torch.tensor([[0, 0], [1, 1]])
        assert abs(adjusted_rand(1 - y, y, 2) - 1) < 1e-8
        print("smoke ok: unsupervised loss and permutation-invariant ARI")
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch40-unsupervised-mi",
        config=vars(a),
    )
    train = DataLoader(ImagesOnly(a.data, "train"), 8, shuffle=True, num_workers=0)
    val = DataLoader(ImagesOnly(a.data, "val", True), 8, shuffle=False, num_workers=0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Path("results").mkdir(exist_ok=True)
    for e in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for x in train:
            x = x.to(device)
            loss = information_loss(model(view(x)), model(view(x)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            seen += len(x)
        # 不用标签选 checkpoint；只保存最后一轮，标签仅用于描述性评估。
        ari = evaluate(model, val, device, a.clusters)
        swanlab.log(
            {"train/negative_mi_regularized": total / seen, "val/ARI_diagnostic": ari},
            step=e,
        )
        print(e, total / seen, ari, flush=True)
    torch.save(model.state_dict(), "results/unsupervised_last.pth")
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke
python unsupervised.py --smoke
python main.py --episodes 3000 --domain color --device cuda:0
# 在独立目录测试外观变化，避免覆盖检查点。
python main.py --episodes 3000 --domain gray --device cuda:0
python unsupervised.py --epochs 30 --clusters 21 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 少样本协议的细节

训练图片只要含 11–20 任一类别就排除，避免新类别以背景形式混入训练。验证从官方 train 中选择 11–15 类，且排除包含 16–20 类的图；最后保留类别从官方 val 取 16–20 类。官方 val 在这份自定义协议中充当最后保留集，因此报告名称为 `heldout`，不是官方测试集。

代码启动时打印每类可用图像数，只保留至少两张图的类别。该划分不是 PASCAL-5i 标准四折，不能把结果写成标准 1-shot PASCAL-5i 成绩。若进入论文实验，应替换为既定 fold，并固定 episode 列表、多种随机种子。

支持掩膜下采样用 area，得到每个特征单元中前景/背景的覆盖比例，然后做 masked average pooling。255 void 在两个原型里都不参与。查询特征与两个归一化原型做余弦相似度，得到 `[B,2,H,W]` logits；模型没有固定的“狗分类头”，类别由本 episode 的支持样本指定。

## 跨域实验要分清哪些信息可用

`--domain gray` 只在验证/最终查询图上转灰度，训练仍使用源域彩色图，支持图也保持彩色。这样测量颜色线索变化带来的鲁棒性，不涉及目标域适配。若训练时看到目标域无标签图片，应另称无监督域适配，并说明图片范围；若使用目标域支持 mask，则是带少样本标签的适配，不能继续称完全无监督。

扩展到遥感时，先按地理区域、时间或传感器切分，再做裁块；不能先从同一大图裁出大量近邻块再随机分 train/test。类别体系也要对齐，例如“建筑物”与“建筑屋顶”并不一定是同一标注定义。保留支持/查询的地理隔离比增加一个注意力模块更能保证实验可信。

## 无标签像素聚类在优化什么

网络给每个像素 K 个聚类概率。两个视图没有几何变化，因此同一坐标对应同一内容；联合概率矩阵由所有配对像素的外积平均得到，优化 $I(C_1;C_2)=\sum_{ij}P_{ij}\log(P_{ij}/P_iP_j)$。只最小化两视图差异容易全部输出同一类，互信息还鼓励非退化的边缘分布。小的空间平滑项减少碎片，但可能抹掉细物体。

训练数据集 `ImagesOnly(...,labels=False)` 只打开 JPEG，不打开 mask。验证才读取标签计算 ARI。ARI 不依赖聚类编号与类别编号一致，因此不需要用验证标签给聚类重命名。ARI 接近 1 表示两种像素划分一致，随机划分通常接近 0，也可以为负；它不是 mIoU。

代码每轮显示 ARI 供学习诊断，但不按 ARI 保存最佳权重，只保存最后一轮。若据此调超参数，应坦诚承认使用了标签进行模型选择，并另留真正未看的评估集。网络可能聚类纹理、颜色而非语义；高互信息本身不保证语义识别。

## 有目的地改实验

1. **支持域与查询域交叉**：依次测试彩→彩、彩→灰、灰→灰，保持相同 episode 图像和模型。区分“域不匹配”与“信息被去除”的影响。
2. **前景原型数量**：将单一前景原型改为在支持前景特征上做 2–4 个聚类，查询取最大相似度；先检查支持前景像素是否足够，再讨论多模态外观。
3. **无监督簇数**：`--clusters 8`、21、40，保持训练预算和 ARI 计算方式一致。更多簇可能改善局部划分却使语义过分碎片化，必须查看聚类图。
4. **空间变换**：若在互信息实验加入翻转，需要把预测反向翻转后再计算配对矩阵；否则同一坐标不再代表同一像素，目标含义已经改变。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [PANet 原型少样本分割](https://arxiv.org/abs/1908.06391)
- [Invariant Information Clustering](https://arxiv.org/abs/1807.06653)
- [STEGO：无监督语义分割](https://arxiv.org/abs/2203.08414)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
