# 第 32 章　目标检测基础：框坐标、IoU、NMS 和 AP

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch32_detection_basics`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

先实现不依赖 torchvision 的 IoU、框编码、NMS、按类别抑制和全点积分 AP，再训练一个“每张图只定位最大非 difficult 目标”的 CNN。这样可以先把回归、分类、匹配和排序评价跑通，下一章再处理多目标候选框。**主模型是单目标定位器，不是完整多目标 VOC 检测器。** 其 AP 指标命名为 `largest_object_ap50`，不能写作 VOC 官方 mAP。

IoU 是交集面积除以并集面积；对角线两个坐标分别为左上和右下。分类正确不保证定位正确，IoU 高也不保证类别正确。AP 同时要求类别匹配、定位达标，并通过预测置信度排序构造 precision-recall 曲线。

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

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from data import loaders, regular_targets
from boxes import box_iou, to_xyxy, to_cxcywh, nms, mean_ap


class Localizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.cls = nn.Linear(128, 20)
        self.box = nn.Linear(128, 4)

    def forward(self, x):
        h = self.body(x)
        return self.cls(h), self.box(h).sigmoid()


def choose(targets):
    ids = []
    boxes = []
    labels = []
    for i, t in enumerate(targets):
        if len(t["boxes"]) == 0:
            continue
        area = (t["boxes"][:, 2:] - t["boxes"][:, :2]).prod(1)
        j = area.argmax()
        ids.append(i)
        boxes.append(t["boxes"][j])
        labels.append(t["labels"][j])
    return (
        ids,
        torch.stack(boxes) if boxes else None,
        torch.stack(labels) if labels else None,
    )


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    ious = []
    correct = 0
    count = 0
    predictions = []
    truths = []
    for x, targets in loader:
        regular = regular_targets(targets, device)
        ids, gt, y = choose(regular)
        if not ids:
            continue
        logits, b = model(x.to(device)[ids])
        boxes = to_xyxy(b).clamp(0, 1)
        scores, labels = logits.softmax(1).max(1)
        ious.extend(box_iou(boxes, gt).diag().cpu().tolist())
        correct += (labels == y).sum().item()
        count += len(ids)
        for j in range(len(ids)):
            predictions.append(
                {
                    "boxes": boxes[j : j + 1].cpu(),
                    "labels": labels[j : j + 1].cpu(),
                    "scores": scores[j : j + 1].cpu(),
                }
            )
            truths.append(
                {
                    "boxes": gt[j : j + 1].cpu(),
                    "labels": y[j : j + 1].cpu(),
                    "difficult": torch.zeros(1, dtype=torch.bool),
                }
            )
    return {
        "mean_iou": sum(ious) / len(ious),
        "class_accuracy": correct / count,
        "largest_object_ap50": mean_ap(predictions, truths),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/VOCdevkit/VOC2007")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = Localizer().to(device)
    if a.smoke:
        torch.set_num_threads(1)
        logits, boxes = model(torch.rand(2, 3, 128, 128))
        loss = F.cross_entropy(logits, torch.tensor([0, 1])) + F.l1_loss(
            boxes, torch.ones(2, 4) * 0.5
        )
        loss.backward()
        assert torch.isfinite(loss)
        identical = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
        assert torch.allclose(box_iou(identical, identical), torch.ones(2, 2))
        assert len(nms(identical, torch.tensor([0.9, 0.8]))) == 1
        target = {
            "boxes": identical[:1],
            "labels": torch.tensor([0]),
            "difficult": torch.tensor([False]),
        }
        prediction = {**target, "scores": torch.tensor([0.9])}
        assert abs(mean_ap([prediction], [target]) - 1) < 1e-6
        print("smoke ok: loss, IoU, NMS, perfect AP")
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch32-localization",
        config=vars(a),
    )
    train, val = loaders(a.data, batch=32)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    Path("results").mkdir(exist_ok=True)
    best = -1.0
    for e in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for x, targets in train:
            ids, boxes, labels = choose(regular_targets(targets, device))
            if not ids:
                continue
            logits, pred = model(x.to(device)[ids])
            loss = F.cross_entropy(logits, labels) + 5 * F.smooth_l1_loss(
                pred, to_cxcywh(boxes)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
            seen += len(ids)
        metrics = evaluate(model, val, device)
        swanlab.log(
            {"train/loss": total / seen, **{"val/" + k: v for k, v in metrics.items()}},
            step=e,
        )
        print(e, metrics, flush=True)
        if metrics["mean_iou"] > best:
            best = metrics["mean_iou"]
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

## 坐标约定必须先统一

`xyxy` 表示 `(xmin,ymin,xmax,ymax)`，`cxcywh` 表示中心与宽高。网络回归 sigmoid 后的中心和宽高，转换成角坐标时可能超出图像，推理会裁剪到 `[0,1]`。真实框先按原始图像尺寸归一化，因此直接缩放图像后不再重复缩放坐标。

回归编码使用相对于 anchor 的中心偏移和宽高对数：较大的目标不需要预测特别大的绝对像素值。`decode_boxes` 对指数的输入做截断，防止随机初始化期间产生无限大宽高。它们在本章作为可运行基础函数，下一类两阶段检测器会实际使用。

## NMS 与 AP 各自解决什么

NMS 是推理时去除同一目标的重复框：选最高分框，再删除与它 IoU 太高的同类框。类别不同的重叠框不应直接互相抑制，因此另有 `class_nms`。AP 则是评估：每个真实目标只能被一个预测命中，后续重复预测记为 FP。二者都涉及 IoU，但一个改变输出，一个评估输出。

这里采用全点插值积分 AP，并非 VOC2007 历史上的 11-point 版本。`mean_ap` 保留 difficult 标注：与 difficult 目标匹配的预测不计 TP/FP；没有非 difficult 真值的类别不进入平均。若在少量调试图上评估，应注明参与平均的类别范围。

## 主实验的阅读顺序

`choose` 只选每张图最大非 difficult 目标，标签与框一起选；没有普通目标的图像跳过。这个人工约束让 GAP 后的单个预测向量合理，但丢掉了小目标和多目标需求。训练目标是分类 CE 加 5 倍 SmoothL1，分别对应“是什么”和“在哪里”。

SwanLab 中同时看 mean IoU、分类准确率和限定任务 AP50。如果分类高而 IoU 低，优先画框核对坐标；若两个都低，再检查图像范围和模型容量。未经可视化确认不要把低 AP 直接归因于模型不够深。

## 有目的地改实验

1. **IoU 阈值**：把 AP 评估阈值从 0.5 改为 0.75，预测完全相同；检查更严格定位要求如何影响分数。
2. **NMS 阈值**：在烟测中增加一个部分重叠框，分别设阈值 0.3 与 0.7，打印保留索引，理解拥挤目标与重复框的权衡。
3. **回归权重**：把主损失中的 5 改为 1、10，保持其余设置一致。分别看类别准确率与 IoU，而非只看总 loss。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [VOC2007 官方数据集](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/index.html)
- [VOC 官方评价说明](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/htmldoc/)
- [Generalized IoU 论文](https://arxiv.org/abs/1902.09630)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
