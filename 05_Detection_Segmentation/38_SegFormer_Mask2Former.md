# 第 38 章　Transformer 分割：SegFormer 与 Mask2Former 的两种输出方式

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch38_segformer_mask2former`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

比较层级 Transformer+多尺度像素头，以及“预测掩膜集合再合成语义图”的方法。主代码实现 overlap patch embedding、空间缩减注意力、带深度卷积的 MLP、多尺度融合；另一分支实现 mask query、基于当前掩膜的注意力限制、分类/掩膜联合输出、匈牙利匹配和 BCE+Dice。

这是小型机制实现：SegFormer 分支只有三个 stage、每 stage 一个 block，不是标准 MiT-B0；Mask2Former 分支使用简单 FPN 像素解码器、三层 query 更新、完整低分辨率 mask 损失，没有 deformable pixel decoder、点采样、多层辅助损失。不能用文件里的类名把它当成官方完整模型。

前者直接产生每像素类别 logits；后者先输出 Q 个掩膜及其类别，再计算 $S_{c,h,w}=\sum_q p_q(c)\sigma(M_{q,h,w})$。同一个“分割任务”可以使用不同的预测参数化。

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
from torch.utils.data import Dataset, DataLoader


class VOCSeg(Dataset):
    def __init__(self, root, split, size=128, augment=False):
        self.root = Path(root)
        self.size = size
        self.augment = augment
        self.ids = (
            (self.root / "ImageSets/Segmentation" / f"{split}.txt").read_text().split()
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        key = self.ids[i]
        image = Image.open(self.root / "JPEGImages" / f"{key}.jpg").convert("RGB")
        mask = Image.open(self.root / "SegmentationClass" / f"{key}.png")
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        y = torch.from_numpy(np.array(mask, dtype=np.int64))
        if self.augment and torch.rand(()) < 0.5:
            x = x.flip(-1)
            y = y.flip(-1)
        return x, y


def loaders(root, size=128, batch=8):
    return (
        DataLoader(
            VOCSeg(root, "train", size, True), batch, shuffle=True, num_workers=0
        ),
        DataLoader(
            VOCSeg(root, "val", size, False), batch, shuffle=False, num_workers=0
        ),
    )


def save_prediction(x, y, pred, path):
    colors = np.random.default_rng(0).integers(0, 256, (256, 3), dtype=np.uint8)
    colors[0] = 0
    colors[255] = [255, 255, 255]
    image = (x.cpu().permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
    target = colors[y.cpu().numpy()]
    prediction = colors[pred.cpu().numpy()]
    Image.fromarray(np.concatenate([image, target, prediction], axis=1)).save(path)
```

### 文件：`model.py`

<!-- file: model.py -->
```python
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

MODEL_NAMES = ["segformer", "mask2former"]


class MixBlock(nn.Module):
    def __init__(self, channels, reduction):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.reduce = (
            nn.Conv2d(channels, channels, reduction, reduction)
            if reduction > 1
            else nn.Identity()
        )
        self.norm_kv = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.fc1 = nn.Linear(channels, channels * 4)
        self.dw = nn.Conv2d(
            channels * 4, channels * 4, 3, padding=1, groups=channels * 4
        )
        self.fc2 = nn.Linear(channels * 4, channels)

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        q = self.norm1(tokens)
        kv = self.norm_kv(self.reduce(x).flatten(2).transpose(1, 2))
        tokens = tokens + self.attn(q, kv, kv, need_weights=False)[0]
        z = self.fc1(self.norm2(tokens)).transpose(1, 2).reshape(b, c * 4, h, w)
        z = F.gelu(self.dw(z)).flatten(2).transpose(1, 2)
        return (tokens + self.fc2(z)).transpose(1, 2).reshape(b, c, h, w)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [32, 64, 128]
        self.patch = nn.ModuleList(
            [
                nn.Conv2d(3, 32, 7, 4, 3),
                nn.Conv2d(32, 64, 3, 2, 1),
                nn.Conv2d(64, 128, 3, 2, 1),
            ]
        )
        self.stages = nn.ModuleList([MixBlock(c, r) for c, r in zip(dims, [4, 2, 1])])

    def forward(self, x):
        results = []
        for embed, stage in zip(self.patch, self.stages):
            x = stage(embed(x))
            results.append(x)
        return results


class SegFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.project = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in [32, 64, 128]])
        self.fuse = nn.Sequential(
            nn.Conv2d(192, 64, 1), nn.GELU(), nn.Conv2d(64, 21, 1)
        )

    def forward(self, x):
        features = self.encoder(x)
        target = features[0].shape[-2:]
        levels = [
            F.interpolate(p(f), size=target, mode="bilinear", align_corners=False)
            for p, f in zip(self.project, features)
        ]
        logits = self.fuse(torch.cat(levels, 1))
        return F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )

    def training_loss(self, x, y):
        return F.cross_entropy(self(x), y, ignore_index=255, reduction="sum") / (
            y != 255
        ).sum().clamp_min(1)


class MaskLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.MultiheadAttention(64, 4, batch_first=True)
        self.self_attn = nn.MultiheadAttention(64, 4, batch_first=True)
        self.norm = nn.ModuleList([nn.LayerNorm(64) for _ in range(3)])
        self.ff = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))

    def forward(self, q, memory, mask):
        q = self.norm[0](
            q + self.cross(q, memory, memory, attn_mask=mask, need_weights=False)[0]
        )
        q = self.norm[1](q + self.self_attn(q, q, q, need_weights=False)[0])
        return self.norm[2](q + self.ff(q))


class Mask2Former(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.lateral = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in [32, 64, 128]])
        self.pixel = nn.Conv2d(64, 64, 3, padding=1)
        self.query = nn.Parameter(torch.randn(32, 64) * 0.02)
        self.layers = nn.ModuleList([MaskLayer() for _ in range(3)])
        self.classifier = nn.Linear(64, 22)
        self.mask_embed = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))

    def predict_set(self, x):
        features = [p(f) for p, f in zip(self.lateral, self.encoder(x))]
        for i in [1, 0]:
            features[i] = features[i] + F.interpolate(
                features[i + 1], size=features[i].shape[-2:], mode="nearest"
            )
        pixels = self.pixel(features[0])
        q = self.query[None].expand(len(x), -1, -1)
        masks = torch.einsum("bqc,bchw->bqhw", self.mask_embed(q), pixels)
        for layer, feature in zip(self.layers, reversed(features)):
            restriction = (
                F.interpolate(
                    masks.detach(),
                    size=feature.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).flatten(2)
                < 0
            )
            # 某 query 若把整层都遮住，开放这一行以免 attention 产生 NaN。
            restriction = restriction & ~restriction.all(-1, keepdim=True)
            restriction = restriction.repeat_interleave(4, dim=0)
            q = layer(q, feature.flatten(2).transpose(1, 2), restriction)
            masks = torch.einsum("bqc,bchw->bqhw", self.mask_embed(q), pixels)
        return self.classifier(q), masks

    def forward(self, x):
        classes, masks = self.predict_set(x)
        scores = torch.einsum(
            "bqc,bqhw->bchw", classes.softmax(-1)[:, :, :21], masks.sigmoid()
        )
        return F.interpolate(
            scores.clamp_min(1e-7).log(),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def training_loss(self, x, y):
        classes, masks = self.predict_set(x)
        small = F.interpolate(
            y[:, None].float(), size=masks.shape[-2:], mode="nearest"
        )[:, 0].long()
        expected = torch.full(classes.shape[:2], 21, dtype=torch.long, device=x.device)
        mask_loss = masks.sum() * 0
        n = 0
        for i in range(len(x)):
            valid = small[i] != 255
            labels = small[i][valid].unique()
            if not len(labels):
                continue
            gt = torch.stack([(small[i] == c).float()[valid] for c in labels])
            logits = masks[i, :, valid]
            prob = logits.sigmoid()
            with torch.no_grad():
                bce = (
                    -(F.logsigmoid(logits) @ gt.T + F.logsigmoid(-logits) @ (1 - gt).T)
                    / gt.shape[1]
                )
                dice = 1 - (2 * prob @ gt.T + 1) / (
                    prob.sum(1)[:, None] + gt.sum(1)[None] + 1
                )
                cost = -classes[i].softmax(-1)[:, labels] + 5 * bce + 5 * dice
                rows, cols = linear_sum_assignment(cost.cpu().numpy())
                rows = torch.as_tensor(rows, device=x.device)
                cols = torch.as_tensor(cols, device=x.device)
            expected[i, rows] = labels[cols]
            selected = logits[rows]
            target = gt[cols]
            probability = selected.sigmoid()
            bce = F.binary_cross_entropy_with_logits(
                selected, target, reduction="none"
            ).mean(1)
            dice = 1 - (2 * (probability * target).sum(1) + 1) / (
                probability.sum(1) + target.sum(1) + 1
            )
            mask_loss = mask_loss + 5 * (bce + dice).sum()
            n += len(rows)
        weight = classes.new_ones(22)
        weight[-1] = 0.1
        return F.cross_entropy(
            classes.transpose(1, 2), expected, weight=weight
        ) + mask_loss / max(1, n)


def build_model(name):
    return SegFormer() if name == "segformer" else Mask2Former()
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
from pathlib import Path
import torch
from torch.nn import functional as F
from data import loaders, save_prediction
from model import build_model, MODEL_NAMES


def pixel_loss(logits, y):
    loss = F.cross_entropy(logits, y, ignore_index=255, reduction="sum")
    return loss / (y != 255).sum().clamp_min(1)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    confusion = torch.zeros(21, 21, device=device, dtype=torch.long)
    total = 0.0
    valid_pixels = 0
    example = None
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = logits.argmax(1)
        valid = y != 255
        pixels = int(valid.sum())
        total += F.cross_entropy(logits, y, ignore_index=255, reduction="sum").item()
        valid_pixels += pixels
        ids = y[valid] * 21 + pred[valid]
        confusion += torch.bincount(ids, minlength=441).view(21, 21)
        if example is None:
            example = (x[0].cpu(), y[0].cpu(), pred[0].cpu())
    intersection = confusion.diag().float()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    present = union > 0
    miou = (intersection[present] / union[present]).mean().item()
    acc = intersection.sum().item() / confusion.sum().clamp_min(1).item()
    save_prediction(*example, "results/prediction.png")
    return {"loss": total / max(1, valid_pixels), "miou": miou, "pixel_accuracy": acc}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/VOCdevkit/VOC2012")
    p.add_argument("--model", choices=MODEL_NAMES, default=MODEL_NAMES[0])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = build_model(a.model).to(device)
    if a.smoke:
        torch.set_num_threads(1)
        x = torch.rand(2, 3, 64, 64)
        y = torch.randint(0, 21, (2, 64, 64))
        y[:, :4] = 255
        out = model(x)
        loss = model.training_loss(x, y)
        loss.backward()
        assert out.shape == (2, 21, 64, 64) and torch.isfinite(loss)
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        print("smoke ok", a.model, tuple(out.shape), float(loss.detach()))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch38-" + a.model,
        config=vars(a),
    )
    train, val = loaders(a.data, a.size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    Path("results").mkdir(exist_ok=True)
    best = -1.0
    for e in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            loss = model.training_loss(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            n = int((y != 255).sum())
            total += loss.item() * n
            count += n
        metrics = evaluate(model, val, device)
        swanlab.log(
            {
                "train/loss": total / max(1, count),
                **{"val/" + k: v for k, v in metrics.items()},
                "images/prediction": swanlab.Image("results/prediction.png"),
            },
            step=e,
        )
        print(e, metrics, flush=True)
        if metrics["miou"] > best:
            best = metrics["miou"]
            torch.save(model.state_dict(), "results/best.pth")
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python -m pip install scipy
python main.py --smoke --model segformer
python main.py --smoke --model mask2former
python main.py --model segformer --epochs 30 --device cuda:0
python main.py --model mask2former --epochs 30 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## SegFormer 型分支

128 图像依次变为 32×32、16×16、8×8，通道 32、64、128。每层 query 使用完整 token，key/value 先空间缩减，以减少注意力矩阵。不是简单把所有 token 丢到同一个全局 Transformer 后直接 reshape。

MLP 中插入 depthwise 3×3 卷积，让 token 通道变换同时利用局部空间结构。三个尺度分别投影到 64 通道，上采样到最高分辨率后拼接，用轻量 head 输出语义图。教学实现保留机制，但层数和空间缩减率较小。

## Mask2Former 型分支

32 个 query 对应 32 个候选掩膜，分类有 22 种：VOC 的 21 个像素类（包括背景）再加 no-object。一个背景语义区域也可以是有类别的 mask；它与“多余 query 没有任何对象”不是同一个概念。

每次 decoder 更新前，把当前 mask 插值到当前特征尺度，负 logits 区域禁止 query 读取。该布尔限制来自 detach 后的预测，梯度仍通过 mask 损失和有效注意力路径传播。若某 query 全部位置都被屏蔽，代码开放这一行，防止 softmax 对全负无穷输入产生 NaN。

训练把一张图的每个出现语义类合成一个二值 mask，再匹配 query，因此这是**语义分割的集合目标**，没有区分同类多个实例。若要实例分割，必须从 `SegmentationObject` 构造独立对象 mask 和类别，而不是只替换指标名称。

## 损失和评估的不同层级

SegFormer 分支用像素 CE；mask 分支用 query 类别 CE、二值 BCE 和 Dice。验证阶段统一合成语义图计算 mIoU，所以不同分支训练损失的数值不适合直接比较。训练后用验证 mIoU 选权重，不能用 mask分支较低的总 loss 推断它优于像素分支。

匹配与损失只考虑非 void 像素，低分辨率目标由最近邻缩放产生。小物体可能在缩小后消失，这是教学输入尺寸的限制。SwanLab 中查看语义边界、类别分布，以及 mask 分支是否长期只使用极少数 query。

## 有目的地改实验

1. **注意力限制**：把 restriction 全部设为 False，保持其余参数与损失不变，比较收敛、显存及 mask query 使用情况。
2. **query 容量**：32 改成 16 时，一张图最多可能出现 21 个语义类，必须先确保 query 数足以容纳当前真值集合，或明确限制训练协议。不要静默丢目标。
3. **空间缩减**：SegFormer 第一个 stage 的 reduction 从 4 改为 2，记录真实 attention 内存与 mIoU；较多 key/value token 会增加计算，不保证效果必然更好。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [SegFormer 原始论文](https://arxiv.org/abs/2105.15203)
- [Mask2Former 原始论文](https://arxiv.org/abs/2112.01527)
- [Mask2Former 官方实现](https://github.com/facebookresearch/Mask2Former)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
