# 第 37 章　PSPNet 与 DeepLabV3+：扩大上下文并恢复边界

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch37_pspnet_deeplab`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

在同一个小型 backbone 上比较 Pyramid Pooling 和 ASPP+低层解码。主模型保留 PSP 的多尺度池化、DeepLabV3+ 的空洞上下文与低层融合思路，但没有原论文的 ResNet/Xception backbone、深度可分离 ASPP、多尺度推理和训练日程。本文名称用于说明对应机制，实际实验需标为教学版本。

空洞卷积的有效核宽为 $k_{eff}=k+(k-1)(d-1)$；3×3、dilation=4 的采样覆盖宽度为 9，但实际仍只有 9 个核权重位置。PSP 则在不同网格大小上池化，然后恢复到原空间尺寸。两者都增加上下文，却以不同方式聚合信息。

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

MODEL_NAMES = ["deeplab", "psp"]


def conv(cin, cout, k=3, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(
            cin,
            cout,
            k,
            stride,
            padding=(k // 2) * dilation,
            dilation=dilation,
            bias=False,
        ),
        nn.GroupNorm(8, cout),
        nn.ReLU(),
    )


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = conv(3, 32, 3, 2)
        self.high = nn.Sequential(
            conv(32, 64, 3, 2), conv(64, 128, 3, 2), conv(128, 128, 3, 1, 2)
        )

    def forward(self, x):
        low = self.low(x)
        return low, self.high(low)


class PyramidPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = [1, 2, 3, 6]
        self.branches = nn.ModuleList([conv(128, 32, 1) for _ in self.sizes])
        self.fuse = conv(256, 128)

    def forward(self, x):
        levels = [x]
        for size, layer in zip(self.sizes, self.branches):
            z = layer(F.adaptive_avg_pool2d(x, size))
            levels.append(
                F.interpolate(
                    z, size=x.shape[-2:], mode="bilinear", align_corners=False
                )
            )
        return self.fuse(torch.cat(levels, 1))


class ASPP(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.ModuleList(
            [
                conv(128, 32, 1),
                conv(128, 32, 3, dilation=2),
                conv(128, 32, 3, dilation=4),
                conv(128, 32, 3, dilation=6),
            ]
        )
        self.global_branch = conv(128, 32, 1)
        self.fuse = conv(160, 128, 1)

    def forward(self, x):
        levels = [layer(x) for layer in self.local]
        global_feature = self.global_branch(F.adaptive_avg_pool2d(x, 1))
        levels.append(
            F.interpolate(
                global_feature, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        return self.fuse(torch.cat(levels, 1))


class Segmenter(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.backbone = Backbone()
        self.context = ASPP() if method == "deeplab" else PyramidPooling()
        if method == "deeplab":
            self.low_project = conv(32, 16, 1)
            self.decoder = nn.Sequential(
                conv(144, 64), conv(64, 64), nn.Conv2d(64, 21, 1)
            )
        else:
            self.decoder = nn.Conv2d(128, 21, 1)

    def forward(self, x):
        low, high = self.backbone(x)
        z = self.context(high)
        if self.method == "deeplab":
            z = F.interpolate(
                z, size=low.shape[-2:], mode="bilinear", align_corners=False
            )
            z = torch.cat([z, self.low_project(low)], 1)
        logits = self.decoder(z)
        return F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )


def build_model(name):
    return Segmenter(name)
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
        loss = pixel_loss(out, y)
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
        experiment_name="ch37-" + a.model,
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
            logits = model(x)
            loss = pixel_loss(logits, y)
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
python main.py --smoke --model psp
python main.py --smoke --model deeplab
python main.py --model psp --epochs 30 --device cuda:0
python main.py --model deeplab --epochs 30 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 理解 output stride

主干低层特征是原图 1/2，高层为 1/8。最后一层空洞卷积 stride=1，扩大感受范围但不再降低分辨率。若为了扩大感受野不断 stride=2，会令小物体在特征图中消失；空洞卷积提供了另一个容量与分辨率选择。

本实验高层是 16×16，因此 ASPP dilation 取 2、4、6，而不是机械照抄为高分辨率配置设计的 6、12、18。过大空洞率会让大量采样落在 padding 上，模块形式正确也可能效果很差。

## 两种上下文模块的实际数据流

PSP 把 `[B,128,16,16]` 池化为 1×1、2×2、3×3、6×6；每分支压到 32 通道再上采样，和原始 128 通道拼为 256，最后融合回 128。1×1 分支为整幅特征提供全局上下文，不代表模型已理解对象关系。

ASPP 有 1×1、三种 dilation 的 3×3、全局池化五条支路，每条 32 通道，拼为 160。DeepLab 型解码器再上采样到低层空间，与压缩到 16 通道的浅层特征拼接，避免浅层大量通道压过高层语义。随后两层卷积与分类头输出 logits。

GroupNorm 在池化到 1×1 时仍有多个通道元素参与组内统计，避免小 batch 的 BatchNorm 限制。若把通道设为组数且 batch=1、空间=1×1，每组可能只有一个元素，仍需重新检查。

## 怎样从结果判断上下文是否有用

用同一验证图并排看大区域一致性与小物体边界。PSP 可能改善大区域语义，却不保证所有细节恢复；低层融合可能改善边界，也可能引入纹理噪声。mIoU 是总体评价，建议导出每类 IoU，区分大目标和细小类别。

本章还保留 void 忽略、全验证集混淆矩阵和按像素归一化 loss。若上一实验用了 256 分辨率，这一章也要一致，否则不能把差异全部归于 ASPP。

## 有目的地改实验

1. **ASPP 范围**：在 128 输入下比较 dilation `[1,2,3]` 与 `[2,4,6]`；先画出特征图尺度和采样位置，再解释结果。
2. **低层融合**：把 `low_project(low)` 替换为同形零张量，保持 decoder 参数量不变，观察边界与小类 IoU。
3. **PSP 全局分支**：只去掉 1×1 池化分支，并相应把 fuse 输入 256 改为 224。判断全局信息是否改善类别混淆。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [PSPNet 原始论文](https://arxiv.org/abs/1612.01105)
- [DeepLabV3 原始论文](https://arxiv.org/abs/1706.05587)
- [DeepLabV3+ 原始论文](https://arxiv.org/abs/1802.02611)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
