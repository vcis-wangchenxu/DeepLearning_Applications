# 第 35 章　DETR：用集合预测替代候选框去重

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch35_detr`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

训练一个 CNN+Transformer 的集合检测器：图像特征进入 encoder，100 个学习 query 进入 decoder，每个 query 输出类别和框。训练时用匈牙利算法把预测集合与真实框一对一匹配，剩余 query 学习 no-object；推理不使用 NMS。

这是小型 DETR 机制实现：小 CNN、2 层 encoder/decoder、64 维特征，无预训练、无中间层辅助损失。位置编码直接加入 token，query 作为 decoder 初始表示，未逐层重注入位置；训练预算远小于原论文。需要把它看作能运行的集合预测实验，而非官方 ResNet-50 DETR 的精确复刻。

匹配代价组合类别概率、L1 框距离和 GIoU。匹配是离散操作，不对匈牙利选择求导；选好配对后，分类与框损失对被选预测正常反传。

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
import math
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from boxes import to_cxcywh, to_xyxy, generalized_iou


class Detector(nn.Module):
    def __init__(self, queries=100):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1),
            nn.ReLU(),
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True), 2
        )
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(64, 4, 128, dropout=0.0, batch_first=True), 2
        )
        self.query = nn.Parameter(torch.randn(queries, 64) * 0.02)
        self.cls = nn.Linear(64, 21)
        self.box = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))

    def position(self, h, w, device):
        y, x = torch.meshgrid(
            torch.linspace(0, 1, h, device=device),
            torch.linspace(0, 1, w, device=device),
            indexing="ij",
        )
        freq = torch.exp(-math.log(10000) * torch.arange(16, device=device) / 16)
        px = x.reshape(-1, 1) * 2 * math.pi * freq
        py = y.reshape(-1, 1) * 2 * math.pi * freq
        return torch.cat([px.sin(), px.cos(), py.sin(), py.cos()], 1)[None]

    def forward(self, x):
        f = self.backbone(x)
        h, w = f.shape[-2:]
        tokens = f.flatten(2).transpose(1, 2) + self.position(h, w, x.device)
        memory = self.encoder(tokens)
        queries = self.query[None].expand(len(x), -1, -1)
        output = self.decoder(queries, memory)
        return self.cls(output), self.box(output).sigmoid()

    def loss(self, x, targets):
        logits, pred = self(x)
        b, q, _ = logits.shape
        labels = torch.full((b, q), 20, dtype=torch.long, device=x.device)
        box_loss = pred.sum() * 0
        giou_loss = pred.sum() * 0
        count = 0
        for i, t in enumerate(targets):
            gt = t["boxes"]
            target_labels = t["labels"]
            if len(gt) == 0:
                continue
            assert len(gt) <= q, "increase query count for this image"
            target_boxes = to_cxcywh(gt)
            with torch.no_grad():
                cost = -logits[i].softmax(-1)[:, target_labels]
                cost = (
                    cost
                    + 5 * torch.cdist(pred[i], target_boxes, p=1)
                    - 2 * generalized_iou(to_xyxy(pred[i]), gt)
                )
                rows, cols = linear_sum_assignment(cost.cpu().numpy())
                rows = torch.as_tensor(rows, device=x.device)
                cols = torch.as_tensor(cols, device=x.device)
            labels[i, rows] = target_labels[cols]
            box_loss = box_loss + F.l1_loss(
                pred[i, rows], target_boxes[cols], reduction="sum"
            )
            giou_loss = (
                giou_loss
                + (1 - generalized_iou(to_xyxy(pred[i, rows]), gt[cols]).diag()).sum()
            )
            count += len(rows)
        weights = logits.new_ones(21)
        weights[-1] = 0.1
        classification = F.cross_entropy(logits.transpose(1, 2), labels, weight=weights)
        return {
            "class": classification,
            "l1": 5 * box_loss / max(1, count),
            "giou": 2 * giou_loss / max(1, count),
        }

    @torch.no_grad()
    def predict(self, x):
        logits, pred = self(x)
        result = []
        for l, b in zip(logits, pred):
            scores, labels = l.softmax(-1)[:, :20].max(-1)
            keep = scores > 0.01
            result.append(
                {
                    "boxes": to_xyxy(b[keep]).clamp(0, 1),
                    "scores": scores[keep],
                    "labels": labels[keep],
                }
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
        project="deep-learning-tutorial", experiment_name="ch35-detr", config=vars(a)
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
python -m pip install scipy
python main.py --smoke
python main.py --epochs 50 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 为什么是集合而不是固定索引监督

一张图的真实目标没有天然顺序：XML 中的第一个目标不一定对应 query 0。若直接按列表顺序监督，模型需要学习任意的标注排序。匈牙利匹配求总成本最小的一对一对应，允许每个 query 竞争最合适的目标。匹配成本和最终训练损失相关，但不必是完全相同的表达式。

特征图是 16×16，共 256 个图像 token；每个 query 可跨注意力读取全部 token。分类输出 `[B,100,21]`，第 20 类是 no-object；框输出 `[B,100,4]`，表示归一化中心和宽高。所有真值数目必须不超过 query 数，代码会明确断言，避免静默丢弃目标。

## 空图与背景权重

即使一张图过滤 difficult 后没有普通目标，仍需训练所有 query 的 no-object 分类，框损失应为可反传的零。烟测故意包含一张空目标图，检查该路径。no-object 权重设为 0.1，防止大量空 query 主导训练；这不是把背景样本从数据中删除。

框损失仅对匹配成功的 query 计算，并按匹配数量归一化。GIoU 使用连续框坐标，训练阶段不先裁剪预测框，避免边界处过早失去梯度；绘图和评估时裁剪到图像范围。类别标签从 0 到 19，和 no-object 的 20 不能混淆。

## 如何理解不使用 NMS

一对一匹配会惩罚重复预测同一个目标：只有一个 query 能成为正例，其余重复 query 被要求输出 no-object。充分训练后可减少重复检测，但短训、小模型仍可能重复；不应为了提高分数偷偷加 NMS 后仍称纯 DETR 结果。

SwanLab 观察 `class`、`l1` 和 `giou`。早期分类倾向 no-object 是常见困难，若长期不改善，先检查匹配类别索引、学习率、数据读取，再考虑更长训练或预训练 backbone。小型从零训练模型不保证在 50 轮内达到实用检测质量。

SciPy 匹配在 CPU 执行，会产生数据传输开销；本章为了清晰保留逐图循环。评价使用与前面一致的全点 AP50 和 difficult 规则，而非只统计 matched box 的平均 IoU。

## 有目的地改实验

1. **query 数量**：用 30 与 100 比较，先确保训练图普通目标数均不超过 query 数。记录运行时间和重复框现象。
2. **无 GIoU**：从匹配代价和训练目标分别去掉 GIoU，做两次独立消融；这能区分匹配质量和回归梯度的影响。
3. **位置编码**：把 position 返回全零，对同样预算训练。判断 attention 是否仍能可靠定位，而不只观察分类损失。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [DETR 原始论文](https://arxiv.org/abs/2005.12872)
- [DETR 官方实现](https://github.com/facebookresearch/detr)
- [SciPy linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
