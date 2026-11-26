# 第 33 章　Faster R-CNN 与 FPN：两阶段检测的完整训练链路

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch33_fasterrcnn_fpn`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

实现可训练的两阶段检测教学模型：小型两层特征金字塔、共享 RPN、anchor 匹配、候选框解码与 NMS、双线性 RoI 采样、RoI 分类与回归，最后在 VOC 验证集计算 AP50。每个环节都是真实损失或预测的一部分。

与标准 Faster R-CNN+FPN 的差别：本章只有两个金字塔尺度，每位置一个方形 anchor，RoI 每 bin 只采样一个中心、输出 3×3，采用类别无关框回归、小 CNN 和 128×128 输入；没有 ResNet 预训练、完整 RoIAlign、四五尺度配置。因此称为“两阶段教学模型”，不宣称标准架构复现。

RPN 解决“哪里可能有目标”，RoI 分类头解决“是哪一类”。FPN 用深层语义经上采样和浅层横向特征相加，使不同分辨率的特征都能参与预测。总损失是 RPN 分类/回归与 RoI 分类/回归四项之和。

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
from boxes import box_iou, encode_boxes, decode_boxes, nms, class_nms


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU()
        )
        self.c3 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.ReLU())
        self.c4 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.ReLU())
        self.lat3 = nn.Conv2d(128, 64, 1)
        self.lat4 = nn.Conv2d(256, 64, 1)
        self.out3 = nn.Conv2d(64, 64, 3, padding=1)
        self.out4 = nn.Conv2d(64, 64, 3, padding=1)

    def forward(self, x):
        c3 = self.c3(self.stem(x))
        c4 = self.c4(c3)
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        return [self.out3(p3), self.out4(p4)]


def anchors_for(features):
    anchors = []
    for f, scale in zip(features, [0.2, 0.45]):
        h, w = f.shape[-2:]
        y, x = torch.meshgrid(
            (torch.arange(h, device=f.device) + 0.5) / h,
            (torch.arange(w, device=f.device) + 0.5) / w,
            indexing="ij",
        )
        center = torch.stack([x, y], -1).reshape(-1, 2)
        anchors.append(
            torch.cat([center - scale / 2, center + scale / 2], 1).clamp(0, 1)
        )
    return torch.cat(anchors)


def crop_features(features, boxes):
    # 每个 bin 采样一个中心点；这是简化的双线性 RoI 采样，不是完整 RoIAlign。
    result = features[0].new_zeros(len(boxes), 64, 3, 3)
    size = (boxes[:, 2:] - boxes[:, :2]).prod(1).sqrt()
    for level in range(2):
        ids = torch.where((size < 0.3) if level == 0 else (size >= 0.3))[0]
        if len(ids) == 0:
            continue
        b = boxes[ids]
        axis = (torch.arange(3, device=b.device) + 0.5) / 3
        gx = b[:, 0, None] + axis[None] * (b[:, 2] - b[:, 0])[:, None]
        gy = b[:, 1, None] + axis[None] * (b[:, 3] - b[:, 1])[:, None]
        grid = (
            torch.stack(
                [gx[:, None, :].expand(-1, 3, -1), gy[:, :, None].expand(-1, -1, 3)], -1
            )
            * 2
            - 1
        )
        result[ids] = F.grid_sample(
            features[level].expand(len(ids), -1, -1, -1), grid, align_corners=False
        )
    return result.flatten(1)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Pyramid()
        self.rpn = nn.Conv2d(64, 64, 3, padding=1)
        self.objectness = nn.Conv2d(64, 1, 1)
        self.rpn_box = nn.Conv2d(64, 4, 1)
        self.roi = nn.Sequential(nn.Linear(64 * 3 * 3, 128), nn.ReLU())
        self.cls = nn.Linear(128, 21)
        self.box = nn.Linear(128, 4)

    def forward_features(self, x):
        f = self.backbone(x)
        logits = []
        deltas = []
        for level in f:
            h = F.relu(self.rpn(level))
            logits.append(self.objectness(h).flatten(1))
            deltas.append(self.rpn_box(h).permute(0, 2, 3, 1).reshape(len(x), -1, 4))
        return f, torch.cat(logits, 1), torch.cat(deltas, 1), anchors_for(f)

    def proposals(self, anchors, logits, deltas):
        boxes = decode_boxes(anchors, deltas.detach())
        scores = logits.detach().sigmoid()
        ids = scores.topk(min(256, len(scores))).indices
        keep = nms(boxes[ids], scores[ids], 0.7)[:64]
        return boxes[ids[keep]]

    def loss(self, x, targets):
        features, obj, delta, anchors = self.forward_features(x)
        zero = obj.sum() * 0
        terms = {k: zero for k in ["rpn_class", "rpn_box", "roi_class", "roi_box"]}
        for i, t in enumerate(targets):
            gt = t["boxes"]
            labels = t["labels"]
            n = len(anchors)
            assign = torch.full((n,), -1.0, device=x.device)
            match = torch.zeros(n, dtype=torch.long, device=x.device)
            if len(gt):
                overlaps = box_iou(anchors, gt)
                best, match = overlaps.max(1)
                assign[best < 0.3] = 0
                assign[best >= 0.7] = 1
                forced = overlaps.argmax(0)
                assign[forced] = 1
                match[forced] = torch.arange(len(gt), device=x.device)
            else:
                assign.fill_(0)
            pos = torch.where(assign == 1)[0]
            neg = torch.where(assign == 0)[0]
            pos = pos[torch.randperm(len(pos), device=x.device)[:64]]
            neg = neg[torch.randperm(len(neg), device=x.device)[: 128 - len(pos)]]
            ids = torch.cat([pos, neg])
            terms["rpn_class"] = terms[
                "rpn_class"
            ] + F.binary_cross_entropy_with_logits(obj[i, ids], assign[ids])
            if len(pos):
                encoded = encode_boxes(anchors[pos], gt[match[pos]])
                terms["rpn_box"] = terms["rpn_box"] + F.smooth_l1_loss(
                    delta[i, pos], encoded
                )
            proposals = self.proposals(anchors, obj[i], delta[i])
            if len(gt):
                proposals = torch.cat([proposals, gt])
            roi_labels = torch.zeros(len(proposals), dtype=torch.long, device=x.device)
            if len(gt):
                overlaps = box_iou(proposals, gt)
                score, matched = overlaps.max(1)
                foreground = score >= 0.5
                roi_labels[foreground] = labels[matched[foreground]] + 1
            else:
                foreground = torch.zeros(
                    len(proposals), dtype=torch.bool, device=x.device
                )
            pos = torch.where(foreground)[0][:32]
            neg = torch.where(~foreground)[0][: 64 - len(pos)]
            ids = torch.cat([pos, neg])
            proposal = proposals[ids]
            roi = self.roi(crop_features([f[i : i + 1] for f in features], proposal))
            terms["roi_class"] = terms["roi_class"] + F.cross_entropy(
                self.cls(roi), roi_labels[ids]
            )
            if len(pos):
                encoded = encode_boxes(proposals[pos], gt[matched[pos]])
                terms["roi_box"] = terms["roi_box"] + F.smooth_l1_loss(
                    self.box(roi)[: len(pos)], encoded
                )
        return {k: v / len(x) for k, v in terms.items()}

    @torch.no_grad()
    def predict(self, x):
        features, obj, delta, anchors = self.forward_features(x)
        result = []
        for i in range(len(x)):
            proposals = self.proposals(anchors, obj[i], delta[i])
            h = self.roi(crop_features([f[i : i + 1] for f in features], proposals))
            probability = self.cls(h).softmax(1)[:, 1:]
            scores, labels = probability.max(1)
            boxes = decode_boxes(proposals, self.box(h))
            selected = torch.where(scores > 0.01)[0]
            keep = class_nms(boxes[selected], scores[selected], labels[selected], 0.5)[
                :100
            ]
            ids = selected[keep]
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
        experiment_name="ch33-fasterrcnn-fpn",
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

## 先跟随张量走一遍

128×128 图像经过主干产生 16×16 和 8×8 特征，每层都变为 64 通道。每位置一个 anchor，共 320 个；RPN 输出 `[B,320]` objectness 和 `[B,320,4]` 偏移。两层共享 RPN 卷积和预测层，保持不同尺度的打分规则一致。

训练匹配中 IoU≥0.7 为正、<0.3 为负，中间忽略；每个真实框还强制分配一个最佳 anchor，避免小数据初始阶段没有正例。若多个真值争夺同一 anchor，单一 anchor 仍只能回归一个框，这是少量 anchor 的已知限制。每图采样最多 64 正、总共 128 个用于 RPN 分类。

候选框经过 detach 与 NMS，第二阶段不会对候选选择操作求导，但仍通过 RoI 特征反传到 backbone。训练时把真实框加入 proposal，提高第二阶段早期获得正例的概率；推理时绝不添加真实框。

## RoI 采样和背景类别

根据归一化框面积把 RoI 分到细或粗特征层，用 `grid_sample` 在每个 bin 中心做双线性采样。这里没有假装实现原版 RoIAlign 的全部采样细节。坐标从 `[0,1]` 转为 `[-1,1]`，使用 `align_corners=False`，和文中“连续图像边界”的约定保持一致。

RoI 分类头有 21 类：0 是背景，VOC 类别映射到 1–20。回归损失仅对正 RoI 计算，背景没有合法回归目标。推理去除背景概率，回到 0–19 类别编号，再进行类别内 NMS。忘记加减 1 会在张量尺寸完全正确的情况下造成语义错位。

## SwanLab 诊断

四条 loss 曲线可区分候选质量和第二阶段问题。RPN 分类下降但 AP 不升，先检查候选 recall 和框坐标；RoI 分类下降而回归很高，检查 encode/decode 是否互逆。每轮保存第一张验证图的预测框，标注显示类别编号和置信度，便于识别框集中在角落等错误。

AP 采用本章全点积分、IoU=0.5、128 分辨率、低置信度截断的协议。绘图阈值 0.25 只影响图像显示；AP 使用模型输出中的 0.01 阈值，两者不能混淆。

## 有目的地改实验

1. **FPN 消融**：在 `Pyramid.forward` 中将 `p3` 改为仅 `lat3(c3)`，其他设置不变。比较小框与大框的 recall，再判断横向融合是否有帮助。
2. **候选数量**：把 NMS 后 64 个 proposal 改成 32 或 128，训练/推理都一致修改。测 AP 与每图推理时间，避免只比较参数量。
3. **anchor 尺度**：改 `[0.2,0.45]`，先统计训练真值框宽高分布再选择；不要用验证或测试框重新设计训练 anchors 而不披露。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [Faster R-CNN 原始论文](https://arxiv.org/abs/1506.01497)
- [FPN 原始论文](https://arxiv.org/abs/1612.03144)
- [Mask R-CNN 与 RoIAlign](https://arxiv.org/abs/1703.06870)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
