# 第 36 章　语义分割：FCN 与 U-Net 的像素级预测

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch36_fcn_unet`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

让模型对每一个像素输出 21 类 logits，比较简单全卷积分割网络和带多尺度跳跃连接的 U-Net。完成彩色图与索引 mask 的同步处理、忽略 void 的交叉熵、全验证集混淆矩阵、mIoU 和预测可视化。

本章 FCN 是“小 CNN+1×1 分类头+双线性上采样”的基础实现，不是原论文 VGG FCN-8s；U-Net 使用 padding、GroupNorm、双线性上采样和 21 类输出，不是原始生物医学 valid-conv 配置。保留的是稠密预测及编码器/解码器跳跃连接机制。

每类 $IoU_c=TP_c/(TP_c+FP_c+FN_c)$，mIoU 对参与评估的类别平均。像素准确率可能被大量背景掩盖，因此需同时报告 mIoU 与预测图。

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

MODEL_NAMES = ["unet", "fcn"]


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.ReLU(),
    )


class FCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            block(3, 32),
            nn.MaxPool2d(2),
            block(32, 64),
            nn.MaxPool2d(2),
            block(64, 128),
            nn.MaxPool2d(2),
            block(128, 128),
        )
        self.head = nn.Conv2d(128, 21, 1)

    def forward(self, x):
        logits = self.head(self.body(x))
        return F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = block(3, 32)
        self.e2 = block(32, 64)
        self.e3 = block(64, 128)
        self.bottom = block(128, 256)
        self.d3 = block(384, 128)
        self.d2 = block(192, 64)
        self.d1 = block(96, 32)
        self.head = nn.Conv2d(32, 21, 1)

    def up(self, x, skip, decoder):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return decoder(torch.cat([x, skip], 1))

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        z = self.bottom(F.max_pool2d(e3, 2))
        z = self.up(z, e3, self.d3)
        z = self.up(z, e2, self.d2)
        z = self.up(z, e1, self.d1)
        return self.head(z)


def build_model(name):
    return UNet() if name == "unet" else FCN()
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
        experiment_name="ch36-" + a.model,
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
python main.py --smoke --model unet
python main.py --smoke --model fcn
python main.py --model unet --epochs 30 --size 128 --device cuda:0
# 新目录、同样划分，运行基线。
python main.py --model fcn --epochs 30 --size 128 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 数据处理比模型名字更关键

mask 虽然显示为彩色，文件本身存的是类别索引。转成 RGB 后每个像素有三个颜色通道，不能直接当 21 类交叉熵目标。最近邻缩放保持离散标签；双线性插值会制造不存在的类别值。水平翻转也必须同时作用于图像和 mask。

模型输出 `[B,21,H,W]`，目标是 `[B,H,W]` 的 long。CrossEntropy 内部处理 softmax，所以训练前不显式 softmax。255 像素在 loss 和混淆矩阵中都排除；如果只在其中一个位置忽略，训练与评估协议会不一致。

## U-Net 跳跃连接是什么

下采样让网络看到更大空间上下文，也丢失精细位置。解码时把上采样的深层特征与同尺寸的浅层特征按通道拼接，再用卷积融合。这里是 concat，不是 ResNet 的逐元素相加，通道数因此分别为 256+128、128+64、64+32。

上采样直接指定 skip 的空间尺寸，能容忍输入尺寸不完全被 8 整除；不依赖手写的固定转置卷积输出补偿。默认 128 便于控制算力。模型边界更细是否来自跳跃连接，需要与近似容量基线比较，不能只看模型名。

## 指标与可视化

先累积整个验证集的混淆矩阵，再计算类别 IoU，而不是对每张图的 mIoU 简单平均；两者权重不同。若某类既没有真值也没有预测，union 为零，当前实现从平均中排除并在研究报告中说明。全 VOC 验证通常覆盖多数类别，调试子集则尤其要注意此约定。

预测图从左到右是输入、真值、预测，同一颜色表用于后二者，白色真值区域代表 void。SwanLab 的像素准确率高但 mIoU 低时，先检查前景是否被全部预测成背景。若训练损失下降但边界系统性偏移，检查图像和 mask 的几何变换。

## 有目的地改实验

1. **跳跃连接消融**：U-Net 拼接时把 skip 改为 `torch.zeros_like(skip)`，不改 decoder 通道结构。比较边缘质量，隔离 skip 信息的影响。
2. **输入分辨率**：`--size 128` 与 256 比较，保持数据划分、轮数和优化器一致，记录峰值显存与每轮时间。
3. **类别不平衡**：先统计训练集类别频率，再研究权重交叉熵或 Dice。权重只能由训练标签估计；验收仍使用原始未加权 mIoU。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [FCN 原始论文](https://arxiv.org/abs/1411.4038)
- [U-Net 原始论文](https://arxiv.org/abs/1505.04597)
- [VOC 分割标注规范](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/htmldoc/)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
