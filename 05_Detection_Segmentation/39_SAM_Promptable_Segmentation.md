# 第 39 章　SAM：提示式分割的训练机制与真实模型应用

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch39_sam_promptable_segmentation`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章两条实验路径

**路径 A：训练一个提示条件分割器。** 用 VOC 实例 mask 自动生成框提示，输入 RGB 与框区域通道，输出指定对象的二值掩膜；完成训练、验证、可视化。这是小 CNN 教学实验，用于理解 prompt 如何选择目标，明确不是 SAM 架构或预训练能力的复现。

**路径 B：实际运行官方 SAM ViT-B。** 加载官方权重，用 `SamPredictor` 对 VOC 原尺寸图像提供框或前景点，按模型预测质量选择多掩膜候选，保存覆盖图和条件 IoU。该路径不训练，不需要把 SAM 大模型从零复现。

SAM 的应用接口把图像表示与提示输入分开：图像编码成本可在同图多次提示间复用，提示决定用户要哪个对象。官方 SAM 并不是一个直接输出 VOC 21 类标签的普通语义分割头；类别识别、开放词汇检测和提示式掩膜生成需要区分。

## 数据与环境

使用经典 PASCAL VOC 2012 语义分割数据。由 [VOC2012 官方页面](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/index.html) 获取 `VOCtrainval_11-May-2012.tar`，解压到 `/root/CxW/data`，根目录为 `/root/CxW/data/VOCdevkit/VOC2012`。需要 `JPEGImages`、`SegmentationClass`、`SegmentationObject`、`ImageSets/Segmentation/train.txt` 与 `val.txt`，不要误用检测任务的 Main 划分。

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


class PromptVOC(Dataset):
    def __init__(self, root, split, size=128, training=False, jitter=0.1):
        self.root = Path(root)
        self.size = size
        self.training = training
        self.jitter = jitter
        names = (
            (self.root / "ImageSets/Segmentation" / f"{split}.txt").read_text().split()
        )
        self.ids = []
        for name in names:
            mask = np.array(
                Image.open(self.root / "SegmentationObject" / f"{name}.png").resize(
                    (size, size), Image.Resampling.NEAREST
                )
            )
            ids = np.unique(mask)
            ids = ids[(ids != 0) & (ids != 255)]
            if len(ids):
                self.ids.append(name)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = self.ids[i]
        image = Image.open(self.root / "JPEGImages" / f"{name}.jpg").convert("RGB")
        annotation = Image.open(self.root / "SegmentationObject" / f"{name}.png")
        image = image.resize((self.size, self.size), Image.Resampling.BILINEAR)
        annotation = annotation.resize((self.size, self.size), Image.Resampling.NEAREST)
        raw = np.array(annotation)
        ids, counts = np.unique(raw, return_counts=True)
        valid = (ids != 0) & (ids != 255)
        ids, counts = ids[valid], counts[valid]
        if len(ids) == 0:
            raise ValueError("instance disappeared after resizing; increase --size")
        chosen = (
            int(ids[torch.randint(len(ids), ()).item()])
            if self.training
            else int(ids[counts.argmax()])
        )
        target = torch.from_numpy((raw == chosen).astype(np.float32))
        valid = torch.from_numpy(raw != 255)
        yy, xx = torch.where(target > 0)
        box = torch.tensor(
            [xx.min(), yy.min(), xx.max() + 1, yy.max() + 1], dtype=torch.float32
        )
        if self.training:
            wh = box[2:] - box[:2]
            box += torch.empty(4).uniform_(-self.jitter, self.jitter) * wh.repeat(2)
        box[:2] = box[:2].clamp(0, self.size - 1)
        box[2:] = box[2:].clamp(1, self.size)
        box[2:] = torch.maximum(box[2:], box[:2] + 1)
        y, x = torch.meshgrid(
            torch.arange(self.size), torch.arange(self.size), indexing="ij"
        )
        prompt = ((x >= box[0]) & (y >= box[1]) & (x < box[2]) & (y < box[3])).float()[
            None
        ]
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        return rgb, prompt, target, valid


def loaders(root, size=128, jitter=0.1):
    return (
        DataLoader(
            PromptVOC(root, "train", size, True, jitter), 8, shuffle=True, num_workers=0
        ),
        DataLoader(
            PromptVOC(root, "val", size, False), 8, shuffle=False, num_workers=0
        ),
    )
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from data import loaders


class PromptNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
        )
        self.context = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU()
        )
        self.decode = nn.Sequential(
            nn.Conv2d(96, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 1, 1)
        )

    def forward(self, image, prompt):
        shallow = self.enc(torch.cat([image, prompt], 1))
        context = self.context(shallow)
        context = F.interpolate(
            context, size=shallow.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.decode(torch.cat([shallow, context], 1))[:, 0]


def objective(logits, target, valid):
    valid = valid.float()
    probability = logits.sigmoid()
    bce = (
        F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid
    ).sum() / valid.sum().clamp_min(1)
    inter = (probability * target * valid).flatten(1).sum(1)
    denom = ((probability + target) * valid).flatten(1).sum(1)
    dice = 1 - (2 * inter + 1) / (denom + 1)
    return bce + dice.mean()


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    total = 0.0
    seen = 0
    first = True
    for image, prompt, target, valid in loader:
        image, prompt, target, valid = [
            v.to(device) for v in [image, prompt, target, valid]
        ]
        pred = model(image, prompt) > 0
        inter = (pred & (target > 0) & valid).flatten(1).sum(1)
        union = ((pred | (target > 0)) & valid).flatten(1).sum(1)
        total += (inter / union.clamp_min(1)).sum().item()
        seen += len(image)
        if first:
            rgb = (image[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            truth = np.repeat(
                (target[0].cpu().numpy() * 255).astype(np.uint8)[:, :, None], 3, 2
            )
            result = np.repeat(
                (pred[0].cpu().numpy() * 255).astype(np.uint8)[:, :, None], 3, 2
            )
            Image.fromarray(np.concatenate([rgb, truth, result], 1)).save(
                "results/prediction.png"
            )
            first = False
    return total / seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/VOCdevkit/VOC2012")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--jitter", type=float, default=0.1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = PromptNet().to(device)
    if a.smoke:
        torch.set_num_threads(1)
        x = torch.rand(2, 3, 64, 64)
        prompt = torch.zeros(2, 1, 64, 64)
        prompt[:, :, 8:56, 8:56] = 1
        target = torch.zeros(2, 64, 64)
        target[:, 16:48, 16:48] = 1
        loss = objective(
            model(x, prompt), target, torch.ones_like(target, dtype=torch.bool)
        )
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.enc[0].weight.grad).all()
        print("smoke ok", float(loss.detach()))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch39-prompt-teaching",
        config=vars(a),
    )
    train, val = loaders(a.data, a.size, a.jitter)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    Path("results").mkdir(exist_ok=True)
    best = -1.0
    for e in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for image, prompt, target, valid in train:
            image, prompt, target, valid = [
                v.to(device) for v in [image, prompt, target, valid]
            ]
            loss = objective(model(image, prompt), target, valid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(image)
            seen += len(image)
        iou = evaluate(model, val, device)
        swanlab.log(
            {
                "train/loss": total / seen,
                "val/prompt_iou": iou,
                "images/prediction": swanlab.Image("results/prediction.png"),
            },
            step=e,
        )
        print(e, total / seen, iou, flush=True)
        if iou > best:
            best = iou
            torch.save(model.state_dict(), "results/best.pth")
    swanlab.finish()


if __name__ == "__main__":
    main()
```

### 文件：`sam_apply.py`

<!-- file: sam_apply.py -->
```python
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/VOCdevkit/VOC2012")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prompt", choices=["box", "point"], default="box")
    a = p.parse_args()
    # 仅此官方模型应用脚本需要 segment_anything 及匹配的 torchvision。
    from segment_anything import sam_model_registry, SamPredictor

    root = Path(a.data)
    names = (root / "ImageSets/Segmentation/val.txt").read_text().split()
    selected = None
    for name in names:
        annotation = np.array(Image.open(root / "SegmentationObject" / f"{name}.png"))
        ids, counts = np.unique(annotation, return_counts=True)
        valid = (ids != 0) & (ids != 255)
        if valid.any():
            target_id = ids[valid][counts[valid].argmax()]
            selected = (name, annotation, annotation == target_id)
            break
    if selected is None:
        raise ValueError("no foreground instance in validation split")
    name, annotation, target = selected
    rgb = np.array(Image.open(root / "JPEGImages" / f"{name}.jpg").convert("RGB"))
    yy, xx = np.where(target)
    box = np.array([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1], dtype=np.float32)
    # 使用最靠近前景像素质心的真实前景像素，避免质心落入物体洞内。
    j = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
    point = np.array([[xx[j], yy[j]]], dtype=np.float32)
    model = sam_model_registry["vit_b"](checkpoint=a.checkpoint).to(a.device).eval()
    predictor = SamPredictor(model)
    with torch.inference_mode():
        predictor.set_image(rgb)
        if a.prompt == "box":
            masks, quality, _ = predictor.predict(box=box, multimask_output=True)
        else:
            masks, quality, _ = predictor.predict(
                point_coords=point, point_labels=np.array([1]), multimask_output=True
            )
    chosen = int(quality.argmax())
    prediction = masks[chosen]
    valid = annotation != 255
    intersection = (prediction & target & valid).sum()
    union = ((prediction | target) & valid).sum()
    iou = float(intersection / max(1, union))
    overlay = rgb.copy()
    overlay[prediction] = (
        overlay[prediction] * 0.5 + np.array([255, 0, 0]) * 0.5
    ).astype(np.uint8)
    image = Image.fromarray(overlay)
    draw = ImageDraw.Draw(image)
    if a.prompt == "box":
        draw.rectangle(box.tolist(), outline="yellow", width=3)
    else:
        x, y = point[0]
        draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill="yellow")
    Path("results").mkdir(exist_ok=True)
    image.save("results/sam_prediction.png")
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch39-official-sam",
        config=vars(a),
    )
    swanlab.log(
        {
            "example/iou": iou,
            "example/predicted_quality": float(quality[chosen]),
            "images/prediction": swanlab.Image("results/sam_prediction.png"),
        }
    )
    swanlab.finish()
    print(
        "image",
        name,
        "prompt",
        a.prompt,
        "IoU",
        iou,
        "predicted quality",
        float(quality[chosen]),
    )


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke
python main.py --epochs 30 --jitter 0.1 --device cuda:0
# 路径 B：先按下文准备官方依赖与权重，再执行。
python sam_apply.py --checkpoint /root/CxW/models/sam_vit_b_01ec64.pth --prompt box --device cuda:0
python sam_apply.py --checkpoint /root/CxW/models/sam_vit_b_01ec64.pth --prompt point --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 先理解提示的评估条件

数据从 `SegmentationObject` 读取实例 ID，不能用 `SegmentationClass` 的类别 ID 冒充实例。训练随机选一实例，验证固定选面积最大的实例，依据该实例真值生成框。框在训练时加少量扰动，目标仍是整个实例。

这是一种“已提供真值派生提示”的条件分割评估，不能与无提示全自动分割成绩直接比较。官方 SAM 脚本也使用真值产生前景点或框，目的是统一可复现的提示协议。脚本只展示第一张有实例的验证图，`example/iou` 是单图诊断，不是整个 VOC 的平均成绩。

## 路径 B 的依赖与权重准备

官方 SAM 仓库为 [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything)。它依赖 PyTorch 与 torchvision；SCNet 上必须使用与平台 PyTorch/DTK 匹配的 torchvision 构建。**不要直接执行会自动替换平台 torch 的通用安装命令。** 若平台没有匹配版本，可在另一个已匹配的环境完成路径 B，路径 A 继续使用原 SCNet 环境。

在已具备匹配 torchvision 的环境执行以下命令，`--no-deps` 避免安装 SAM 时自动修改 PyTorch：

```bash
git clone https://github.com/facebookresearch/segment-anything.git
python -m pip install --no-deps -e ./segment-anything
python -m pip install opencv-python-headless
mkdir -p /root/CxW/models
curl -L https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -o /root/CxW/models/sam_vit_b_01ec64.pth
```

权重入口以官方 README 的 Model Checkpoints 为准；下载失败应检查网络和完整文件，不能把 HTML 错误页当成权重。此脚本明确加载 `vit_b`，对应文件不能换成 ViT-H 仍保留模型类型。建议记录所用源码提交与权重名称，避免环境更新后无法复现。

## 官方预测接口需要注意什么

`set_image` 接收 RGB uint8 的 HWC 图像，坐标按原图像素 `(x,y)`，框是 xyxy。不要把训练小模型用的 `[0,1]` CHW 张量直接传进去。Predictor 内部完成必要变换，用户不应先随意 resize 再把原图坐标原封不动传入。

多掩膜输出时用模型返回的 quality 选候选，不使用真值 IoU 挑最优候选，否则会高估实际应用表现。quality 是预测分数，不等于已知真实 IoU。点提示可能对“整个对象还是一个部分”有歧义，框通常提供更多范围信息。

## SwanLab 读图

路径 A 的 `val/prompt_iou` 是每张图固定实例的 IoU 平均，255 void 不参与。路径 B 记录单图条件 IoU、模型质量分数和覆盖图。比较点与框时明确提示信息量不同；不把框提示更好解释成模型突然获得了类别知识。

CPU 冒烟只覆盖教学网络；官方权重加载、匹配 torchvision 和 SCNet 加速路径必须在实际环境运行验证，本章没有声称已测过官方大模型。

## 有目的地改实验

1. **框扰动**：教学路径设置 `--jitter 0`、0.1、0.2，另外固定一个验证扰动方案，评估提示不精确时的鲁棒性。不要训练有扰动而验证偷偷使用更准确提示来混淆比较。
2. **单点与框**：实际 SAM 在相同图像上分别用 point 和 box，记录返回候选、预测质量和真实 IoU。候选选择始终只按模型质量。
3. **同图多次提示**：将 `predictor.set_image(rgb)` 移到交互循环之前，对多个对象连续调用 predict；分别测第一次编码和后续提示延迟。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [SAM 原始论文](https://arxiv.org/abs/2304.02643)
- [SAM 官方仓库和模型权重](https://github.com/facebookresearch/segment-anything)
- [SamPredictor 官方接口实现](https://github.com/facebookresearch/segment-anything/blob/main/segment_anything/predictor.py)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
