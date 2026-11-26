# 第 34 章　一阶段检测：SSD、YOLO 与 Anchor-free 的设计选择

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch34_onestage_ssd_yolo_fcos`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

把一阶段检测器拆成“预测位置、目标分配、回归参数化、类别分数、去重”五件事。主实验实现一个两尺度、共享头的 **FCOS 型 anchor-free 教学检测器**，包含 focal loss、中心采样、尺度分工、ltrb 距离、centerness 和类别内 NMS。它不等于完整 FCOS 配置，也不冒充任何版本 YOLO。

| 路线 | 每个预测位置的起点 | 典型回归对象 | 应用时需要关注 |
| --- | --- | --- | --- |
| SSD | 多尺度特征上的默认框 | 相对默认框的偏移 | anchor 尺度/比例、正负匹配、困难负样本 |
| 早期 YOLO 系列 | 网格及框先验 | 中心、宽高、目标存在性 | 具体版本的分配和损失不能混用 |
| FCOS 型 anchor-free | 特征图上的点 | 到框四边的距离 | 点落在框内不等于一定是优质正例 |

现代 YOLO 是持续演变的系列，“是否有 anchor”不能由名字一概判断；本章讨论设计机制，不把不同版本的配方合并成一个虚构算法。

## 数据与环境

使用经典 PASCAL VOC 2007 的 train/val 图像和 XML 框标注，下载入口为 [VOC2007 官方页面](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/index.html)。将官方 `VOCtrainval_06-Nov-2007.tar` 解压到 `/root/CxW/data`，得到 `/root/CxW/data/VOCdevkit/VOC2007`。本章只需要 train/val 包，不需要测试包。若已有文件可直接执行 `tar -xf VOCtrainval_06-Nov-2007.tar -C /root/CxW/data`。

数据目录中应有 `JPEGImages`、`Annotations`、`ImageSets/Main/train.txt` 和 `val.txt`。训练使用 train，验证使用 val；验证结果用于开发，不能声称是独立测试成绩。代码不导入其他章节，也不依赖 torchvision 检测算子。所需环境为平台 PyTorch、NumPy、Pillow、SwanLab；DETR 额外使用 SciPy 的匈牙利匹配。

为控制教学成本，图像直接缩放到 128×128，并同步把框转换为归一化坐标。这会改变长宽比，也显著损失小目标信息，因此所有结果属于该教学协议，不能与原尺寸 VOC 排行榜对比。XML 的左上坐标减 1，右下坐标保持原值，转换为连续坐标区间；difficult 标记在评估时保留并正确忽略。


## 完整代码

### 文件：`data.py`

<!-- file: data.py -->
```python
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


class VOC(Dataset):
    def __init__(self, root, split="train", size=128):
        self.root = Path(root)
        self.size = size
        self.ids = (self.root / "ImageSets/Main" / f"{split}.txt").read_text().split()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]
        image = Image.open(self.root / "JPEGImages" / f"{name}.jpg").convert("RGB")
        w, h = image.size
        tree = ET.parse(self.root / "Annotations" / f"{name}.xml")
        boxes, labels, difficult = [], [], []
        for obj in tree.findall("object"):
            b = obj.find("bndbox")
            xy = [float(b.find(k).text) for k in ["xmin", "ymin", "xmax", "ymax"]]
            xy = [(xy[0] - 1) / w, (xy[1] - 1) / h, xy[2] / w, xy[3] / h]
            boxes.append(xy)
            labels.append(CLASSES.index(obj.find("name").text))
            difficult.append(int(obj.findtext("difficult", "0")) == 1)
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32)
            .reshape(-1, 4)
            .clamp(0, 1),
            "labels": torch.tensor(labels, dtype=torch.long),
            "difficult": torch.tensor(difficult, dtype=torch.bool),
        }
        return x, target


def collate(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)


def loaders(root, batch=8):
    return (
        DataLoader(
            VOC(root, "train"), batch, shuffle=True, num_workers=0, collate_fn=collate
        ),
        DataLoader(
            VOC(root, "val"), batch, shuffle=False, num_workers=0, collate_fn=collate
        ),
    )


def regular_targets(targets, device):
    result = []
    for t in targets:
        keep = ~t["difficult"]
        result.append(
            {
                "boxes": t["boxes"][keep].to(device),
                "labels": t["labels"][keep].to(device),
            }
        )
    return result
```

### 文件：`boxes.py`

<!-- file: boxes.py -->
```python
import torch


def box_iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    union = area_a[:, None] + area_b[None] - inter
    return inter / union.clamp_min(1e-8)


def generalized_iou(a, b):
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    union = area_a[:, None] + area_b[None] - inter
    outer_lt = torch.minimum(a[:, None, :2], b[None, :, :2])
    outer_rb = torch.maximum(a[:, None, 2:], b[None, :, 2:])
    enclosing = (outer_rb - outer_lt).clamp_min(0).prod(-1).clamp_min(1e-8)
    return inter / union.clamp_min(1e-8) - (enclosing - union) / enclosing


def to_cxcywh(box):
    return torch.cat([(box[:, :2] + box[:, 2:]) / 2, box[:, 2:] - box[:, :2]], 1)


def to_xyxy(box):
    return torch.cat([box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], 1)


def encode_boxes(anchors, target):
    a = to_cxcywh(anchors)
    t = to_cxcywh(target)
    return torch.cat(
        [
            (t[:, :2] - a[:, :2]) / a[:, 2:].clamp_min(1e-6),
            (t[:, 2:].clamp_min(1e-6) / a[:, 2:].clamp_min(1e-6)).log(),
        ],
        1,
    )


def decode_boxes(anchors, delta):
    a = to_cxcywh(anchors)
    c = a[:, :2] + delta[:, :2] * a[:, 2:]
    wh = a[:, 2:] * delta[:, 2:].clamp(-5, 5).exp()
    return to_xyxy(torch.cat([c, wh], 1)).clamp(0, 1)


def nms(boxes, scores, threshold=0.5):
    order = scores.argsort(descending=True)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        order = rest[box_iou(boxes[i : i + 1], boxes[rest])[0] <= threshold]
    return (
        torch.stack(keep)
        if keep
        else torch.empty(0, device=boxes.device, dtype=torch.long)
    )


def class_nms(boxes, scores, labels, threshold=0.5):
    keep = []
    for c in labels.unique():
        ids = torch.where(labels == c)[0]
        keep.append(ids[nms(boxes[ids], scores[ids], threshold)])
    if not keep:
        return torch.empty(0, device=boxes.device, dtype=torch.long)
    ids = torch.cat(keep)
    return ids[scores[ids].argsort(descending=True)]


def mean_ap(predictions, targets, threshold=0.5):
    # 全点积分 AP；同类一对一匹配，difficult 匹配既不算 TP 也不算 FP。
    aps = []
    for c in range(20):
        truth = []
        positives = 0
        detections = []
        for i, (p, t) in enumerate(zip(predictions, targets)):
            mask = t["labels"] == c
            boxes = t["boxes"][mask]
            diff = t["difficult"][mask]
            truth.append([boxes, diff, torch.zeros(len(boxes), dtype=torch.bool)])
            positives += int((~diff).sum())
            for j in torch.where(p["labels"] == c)[0].tolist():
                detections.append((float(p["scores"][j]), i, p["boxes"][j]))
        if positives == 0:
            continue
        detections.sort(key=lambda x: x[0], reverse=True)
        tp = []
        fp = []
        for _, i, box in detections:
            boxes, diff, used = truth[i]
            if not len(boxes):
                tp.append(0.0)
                fp.append(1.0)
                continue
            overlap = box_iou(box[None], boxes)[0]
            value, j = overlap.max(0)
            if value >= threshold:
                if diff[j]:
                    continue
                hit = not bool(used[j])
                used[j] = True
                tp.append(float(hit))
                fp.append(float(not hit))
            else:
                tp.append(0.0)
                fp.append(1.0)
        if not tp:
            aps.append(0.0)
            continue
        tp = torch.tensor(tp).cumsum(0)
        fp = torch.tensor(fp).cumsum(0)
        recall = tp / positives
        precision = tp / (tp + fp).clamp_min(1)
        r = torch.cat([torch.zeros(1), recall, torch.ones(1)])
        p = torch.cat([torch.zeros(1), precision, torch.zeros(1)])
        p = torch.flip(torch.cummax(torch.flip(p, [0]), 0).values, [0])
        aps.append(float(((r[1:] - r[:-1]) * p[1:]).sum()))
    return sum(aps) / len(aps) if aps else float("nan")
```

### 文件：`model.py`

<!-- file: model.py -->
```python
import torch
from torch import nn
from torch.nn import functional as F
from boxes import generalized_iou, class_nms


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.ReLU(),
        )
        self.coarse = nn.Sequential(nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU())
        self.head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.ReLU()
        )
        self.cls = nn.Conv2d(64, 20, 1)
        self.distance = nn.Conv2d(64, 4, 1)
        self.center = nn.Conv2d(64, 1, 1)
        nn.init.constant_(self.cls.bias, -4.595)

    def forward(self, x):
        fine = self.stem(x)
        levels = [fine, self.coarse(fine)]
        classes = []
        distances = []
        centers = []
        points = []
        strides = []
        level_ids = []
        for level, f in enumerate(levels):
            h, w = f.shape[-2:]
            z = self.head(f)
            classes.append(self.cls(z).permute(0, 2, 3, 1).reshape(len(x), -1, 20))
            distances.append(
                F.softplus(self.distance(z)).permute(0, 2, 3, 1).reshape(len(x), -1, 4)
                / h
            )
            centers.append(self.center(z).flatten(1))
            yy, xx = torch.meshgrid(
                (torch.arange(h, device=x.device) + 0.5) / h,
                (torch.arange(w, device=x.device) + 0.5) / w,
                indexing="ij",
            )
            points.append(torch.stack([xx, yy], -1).reshape(-1, 2))
            strides.append(torch.full((h * w,), 1 / h, device=x.device))
            level_ids.append(
                torch.full((h * w,), level, device=x.device, dtype=torch.long)
            )
        return (
            torch.cat(classes, 1),
            torch.cat(distances, 1),
            torch.cat(centers, 1),
            torch.cat(points),
            torch.cat(strides),
            torch.cat(level_ids),
        )

    def boxes(self, points, d):
        return torch.cat([points - d[:, :2], points + d[:, 2:]], 1)

    def loss(self, x, targets):
        cls, dist, ctr, points, stride, levels = self(x)
        terms = {
            "focal": cls.sum() * 0,
            "box": dist.sum() * 0,
            "centerness": ctr.sum() * 0,
        }
        for i, t in enumerate(targets):
            gt = t["boxes"]
            truth = torch.zeros_like(cls[i])
            positive = torch.zeros(len(points), dtype=torch.bool, device=x.device)
            if len(gt):
                lefttop = points[:, None] - gt[None, :, :2]
                rightbottom = gt[None, :, 2:] - points[:, None]
                target_distance = torch.cat([lefttop, rightbottom], -1)
                inside = target_distance.min(-1).values > 0
                gt_center = (gt[:, :2] + gt[:, 2:]) / 2
                near = (points[:, None] - gt_center[None]).abs().max(
                    -1
                ).values <= 1.5 * stride[:, None]
                maximum = target_distance.max(-1).values
                scale_ok = torch.where(
                    levels[:, None] == 0, maximum <= 0.3, maximum > 0.3
                )
                area = (gt[:, 2:] - gt[:, :2]).prod(1)[None].expand(len(points), -1)
                assigned_area = area.masked_fill(
                    ~(inside & near & scale_ok), float("inf")
                )
                value, match = assigned_area.min(1)
                positive = torch.isfinite(value)
                ids = torch.where(positive)[0]
                truth[ids, t["labels"][match[ids]]] = 1
            probability = cls[i].sigmoid()
            pt = probability * truth + (1 - probability) * (1 - truth)
            alpha = 0.25 * truth + 0.75 * (1 - truth)
            normalizer = positive.sum().clamp_min(1)
            terms["focal"] = (
                terms["focal"]
                + (
                    alpha
                    * (1 - pt).pow(2)
                    * F.binary_cross_entropy_with_logits(
                        cls[i], truth, reduction="none"
                    )
                ).sum()
                / normalizer
            )
            if positive.any():
                ids = torch.where(positive)[0]
                target = target_distance[ids, match[ids]]
                lr = target[:, [0, 2]]
                tb = target[:, [1, 3]]
                centerness = (
                    (lr.min(1).values / lr.max(1).values.clamp_min(1e-6))
                    * (tb.min(1).values / tb.max(1).values.clamp_min(1e-6))
                ).sqrt()
                predicted = self.boxes(points[ids], dist[i, ids])
                giou = generalized_iou(predicted, gt[match[ids]]).diag()
                terms["box"] = terms["box"] + (
                    (1 - giou) * centerness
                ).sum() / centerness.sum().clamp_min(1e-6)
                terms["centerness"] = terms[
                    "centerness"
                ] + F.binary_cross_entropy_with_logits(ctr[i, ids], centerness)
        return {k: v / len(x) for k, v in terms.items()}

    @torch.no_grad()
    def predict(self, x):
        cls, dist, ctr, points, _, _ = self(x)
        result = []
        for i in range(len(x)):
            confidence = (cls[i].sigmoid() * ctr[i].sigmoid()[:, None]).sqrt()
            scores, labels = confidence.max(1)
            boxes = self.boxes(points, dist[i]).clamp(0, 1)
            candidates = torch.where(scores > 0.01)[0]
            keep = class_nms(
                boxes[candidates], scores[candidates], labels[candidates], 0.5
            )[:100]
            ids = candidates[keep]
            result.append(
                {"boxes": boxes[ids], "scores": scores[ids], "labels": labels[ids]}
            )
        return result
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from data import loaders, regular_targets
from boxes import mean_ap
from model import Detector


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions = []
    targets = []
    example = None
    for x, gt in loader:
        pred = model.predict(x.to(device))
        cpu = [{k: v.detach().cpu() for k, v in p.items()} for p in pred]
        predictions.extend(cpu)
        targets.extend(gt)
        if example is None:
            example = (x[0], cpu[0])
    score = mean_ap(predictions, targets)
    x, p = example
    image = Image.fromarray((x.permute(1, 2, 0).numpy() * 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for box, label, confidence in zip(p["boxes"], p["labels"], p["scores"]):
        if confidence < 0.25:
            continue
        xy = (box * 128).tolist()
        draw.rectangle(xy, outline="red", width=2)
        draw.text(
            (xy[0], xy[1]), f"{int(label)}:{float(confidence):.2f}", fill="yellow"
        )
    image.save("results/prediction.png")
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/VOCdevkit/VOC2007")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = Detector().to(device)
    if a.smoke:
        torch.set_num_threads(1)
        x = torch.rand(2, 3, 128, 128)
        targets = [
            {
                "boxes": torch.tensor([[0.2, 0.2, 0.7, 0.8]]),
                "labels": torch.tensor([0]),
            },
            {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.long)},
        ]
        terms = model.loss(x, targets)
        loss = sum(terms.values())
        loss.backward()
        assert torch.isfinite(loss)
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        model.eval()
        with torch.no_grad():
            predictions = model.predict(x)
        assert len(predictions) == 2
        assert all(torch.isfinite(p["boxes"]).all() for p in predictions)
        print("smoke ok", {k: float(v.detach()) for k, v in terms.items()})
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch34-anchorfree",
        config=vars(a),
    )
    train, val = loaders(a.data, batch=8)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    Path("results").mkdir(exist_ok=True)
    best = -1.0
    for e in range(1, a.epochs + 1):
        model.train()
        sums = {}
        seen = 0
        for x, targets in train:
            x = x.to(device)
            targets = regular_targets(targets, device)
            terms = model.loss(x, targets)
            loss = sum(terms.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(x)
            seen += len(x)
        ap = evaluate(model, val, device)
        swanlab.log(
            {
                **{"train/" + k: v / seen for k, v in sums.items()},
                "val/ap50": ap,
                "images/prediction": swanlab.Image("results/prediction.png"),
            },
            step=e,
        )
        print(e, {k: v / seen for k, v in sums.items()}, "AP50", ap, flush=True)
        if ap > best:
            best = ap
            torch.save(model.state_dict(), "results/best.pth")
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke
python main.py --epochs 30 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 从每个点生成一个框

每个位置坐标为 $(x,y)$，模型预测非负距离 $(l,t,r,b)$，框为 $(x-l,y-t,x+r,y+b)$。Softplus 保证距离非负，再乘对应 stride 的归一化尺度。分类头使用 20 个独立 sigmoid，而不是 21 类 softmax，因为背景意味着所有类别均为负。

正例必须在真实框内部、靠近中心，并满足当前特征层的尺度范围。若一个点属于多个框，选面积最小的目标，避免同一个位置接收多个不一致回归目标。本实验只有两个层级和简化阈值，小目标可能没有有效中心点，这会限制 recall；正确的改进方向包括更高分辨率层，而非人为把所有点设成正例。

## 为什么加入 focal loss 和 centerness

大部分位置属于背景，普通 BCE 容易被大量容易负例主导。Focal loss 在 BCE 上乘 $(1-p_t)^\gamma$，这里 gamma=2，并用 alpha=0.25 平衡类别。按正例数归一化可稳定不同图片目标数量下的尺度；没有正例时分母至少 1。

Centerness 目标为 $\sqrt{\frac{\min(l,r)}{\max(l,r)}\frac{\min(t,b)}{\max(t,b)}}$。越接近中心通常值越大，但它不是 IoU 的精确预测。推理分数取类别概率与 centerness 的几何平均，降低边缘位置产生的低质量框影响。回归采用 GIoU，可以在预测框与真值不重叠时仍提供几何梯度。

## 和两阶段检测如何公平比较

本章直接从密集位置输出结果，没有 RPN proposal 后再 RoI 分类的步骤，但并不因此保证更快：本地 CPU NMS、特征大小、批处理和设备实现都影响时间。使用相同 128 输入、VOC 划分、训练预算比较，分别报告 AP50 与实际延迟。

在 SwanLab 中 focal loss 高而 box loss低，可能只是正例很少。建议记录每图正例数；正例不足时先检查 assignment，而不是直接增大回归权重。预测图若集中为同类且全图散布低分框，检查分类偏置初始化和 centerness 是否进入推理分数。

## 有目的地改实验

1. **中心区域**：把半径 1.5×stride 改为 0.75 或 3，统计正例数量和验证 AP。较宽区域提供更多监督，也可能加入质量较差的位置。
2. **置信度消融**：推理时仅用类别概率，不乘 centerness；不重新训练即可比较输出排序变化，但结果应标明属于推理消融。
3. **小目标支持**：增加 stride=4 特征层，并重新定义各层尺度范围。保持各目标只在合理层级分配，不能简单复制同一阈值到所有层。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [SSD 原始论文](https://arxiv.org/abs/1512.02325)
- [YOLO 原始论文](https://arxiv.org/abs/1506.02640)
- [FCOS 原始论文](https://arxiv.org/abs/1904.01355)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
