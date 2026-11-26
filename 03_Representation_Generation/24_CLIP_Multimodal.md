# 第 24 章　CLIP 与多模态：把图像和文字放入同一个向量空间

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch24_clip_multimodal`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

训练一个双编码器，用 CIFAR-10 的类别名称生成十条固定文本描述，通过图文相似度完成分类。代码包含图像编码器、字符级 Transformer 文本编码器、对称方向的匹配损失和文本原型预测。

**范围必须说清楚：本实验使用类别标签构造描述，是受监督的图文原型学习，不是从互联网图文对预训练的 CLIP，也不是对未见类别的零样本泛化。** 它适合观察两个编码器如何进入共同空间；下一步应用真实 CLIP 时，应使用官方预训练权重和其 tokenizer、预处理流程。

归一化图像向量 $v$、文本向量 $t$ 的 logits 为 $\exp(s)v^Tt$。CLIP 的一对一图文配对常用双向交叉熵；本实验一批中多张图片可能同属一类，因此文本→图像方向使用多个正例的软标签，避免把相同类别描述错当负例。

## 数据与环境

使用经典 CIFAR-10 的原始 Python 数据包，不依赖 torchvision。只共享原始数据，每章下面的 `data.py` 都重新保存到当前空目录；不导入其他章节文件。数据路径默认 `/root/CxW/data/cifar10/cifar-10-batches-py`，其中有五个 `data_batch_*` 和 `test_batch`。如果尚未下载，可从 [CIFAR 官方页面](https://www.cs.toronto.edu/~kriz/cifar.html) 下载 **CIFAR-10 python version** 后解压。已有数据不要重复下载。

按类别固定划分训练 45,000 张、验证 5,000 张，原始测试 10,000 张用于最后评估。像素先除以 255；本章是否进一步变换由代码明确完成。训练集标签只在需要监督的阶段使用。验证集和测试集均不会被放进自监督预训练。

保留 SCNet 提供的 PyTorch 2.7.1，额外使用 NumPy、Pillow、SwanLab 0.10.6。首次真实训练前在终端执行 `swanlab login`。代码不保存 API Key；CPU 冒烟检查无需登录。


## 完整代码

### 文件：`data.py`

<!-- file: data.py -->
```python
from pathlib import Path
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class CIFAR(Dataset):
    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i].copy()).float() / 255
        return x, int(self.labels[i])


def datasets(root, seed=42):
    root = Path(root)

    def read(name):
        # 只读取从 CIFAR 官方来源取得的 pickle 数据。
        with (root / name).open("rb") as f:
            obj = pickle.load(f, encoding="bytes")
        return obj[b"data"].reshape(-1, 3, 32, 32), np.array(obj[b"labels"])

    pieces = [read(f"data_batch_{i}") for i in range(1, 6)]
    x = np.concatenate([p[0] for p in pieces])
    y = np.concatenate([p[1] for p in pieces])
    rng = np.random.default_rng(seed)
    train_ids, val_ids = [], []
    for c in range(10):
        ids = rng.permutation(np.flatnonzero(y == c))
        val_ids.extend(ids[:500])
        train_ids.extend(ids[500:])
    tx, ty = read("test_batch")
    return (
        CIFAR(x[train_ids], y[train_ids]),
        CIFAR(x[val_ids], y[val_ids]),
        CIFAR(tx, ty),
    )


def loaders(root, batch=64, seed=42):
    train, val, test = datasets(root, seed)
    g = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch, shuffle=True, generator=g, num_workers=0),
        DataLoader(val, batch, shuffle=False, num_workers=0),
        DataLoader(test, batch, shuffle=False, num_workers=0),
    )


def save_grid(x, path, columns=8):
    x = x.detach().cpu().clamp(0, 1)
    n, c, h, w = x.shape
    canvas = np.zeros(
        ((n + columns - 1) // columns * h, columns * w, 3), dtype=np.uint8
    )
    for i in range(n):
        rgb = (x[i].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        if c == 1:
            rgb = np.repeat(rgb, 3, axis=2)
        row, col = divmod(i, columns)
        canvas[row * h : (row + 1) * h, col * w : (col + 1) * w] = rgb
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)
```

### 文件：`support.py`

<!-- file: support.py -->
```python
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


def augment(x):
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    crops = []
    for image in padded:
        i, j = torch.randint(0, 9, (2,)).tolist()
        crop = image[:, i : i + 32, j : j + 32]
        if torch.rand(()) < 0.5:
            crop = crop.flip(-1)
        crops.append(crop)
    x = torch.stack(crops)
    scale = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
    x = (x * scale).clamp(0, 1)
    gray = x.mean(1, keepdim=True).expand_as(x)
    use_gray = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.2
    return torch.where(use_gray, gray, x)
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from data import loaders
from support import Encoder, augment

NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
PROMPTS = ["a photo of a " + name for name in NAMES]
VOCAB = {c: i + 1 for i, c in enumerate(sorted(set("".join(PROMPTS))))}


def tokenize(texts, device):
    # 本实验只有训练时定义好的字符表，0 是 padding。
    result = torch.zeros(len(texts), 32, dtype=torch.long, device=device)
    for i, text in enumerate(texts):
        ids = [VOCAB[c] for c in text]
        result[i, : len(ids)] = torch.tensor(ids, device=device)
    return result


class ImageTextModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = Encoder()
        self.image_projection = nn.Linear(128, 64)
        self.words = nn.Embedding(len(VOCAB) + 1, 64, padding_idx=0)
        self.position = nn.Parameter(torch.randn(1, 32, 64) * 0.02)
        layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.0, batch_first=True)
        self.text = nn.TransformerEncoder(layer, 2)
        self.text_projection = nn.Linear(64, 64)
        self.log_scale = nn.Parameter(torch.tensor(2.6593))

    def encode_image(self, x):
        return F.normalize(self.image_projection(self.image(x)), dim=1)

    def encode_text(self, tokens):
        padding = tokens.eq(0)
        h = self.text(self.words(tokens) + self.position, src_key_padding_mask=padding)
        valid = (~padding).float()[:, :, None]
        h = (h * valid).sum(1) / valid.sum(1).clamp_min(1)
        return F.normalize(self.text_projection(h), dim=1)

    def forward(self, x, tokens):
        scale = self.log_scale.exp().clamp(max=100)
        return scale * self.encode_image(x) @ self.encode_text(tokens).T


def objective(model, x, y, tokens):
    # 仅十个互异文本原型，避免同一类重复文本被错当负样本。
    logits = model(x, tokens)
    image_loss = F.cross_entropy(logits, y)
    mask = y[:, None].eq(torch.arange(10, device=y.device)[None])
    targets = mask.T.float()
    counts = targets.sum(1)
    valid = counts > 0
    targets = targets / counts[:, None].clamp_min(1)
    text_loss = -(targets * F.log_softmax(logits.T, dim=1)).sum(1)[valid].mean()
    return (image_loss + text_loss) / 2


@torch.inference_mode()
def evaluate(model, loader, tokens, device):
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        pred = model(x.to(device), tokens).argmax(1)
        correct += (pred == y.to(device)).sum().item()
        total += len(x)
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = ImageTextModel().to(device)
    tokens = tokenize(PROMPTS, device)
    if a.smoke:
        torch.set_num_threads(1)
        loss = objective(
            model, torch.rand(4, 3, 32, 32), torch.tensor([0, 0, 1, 2]), tokens
        )
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.words.weight.grad).all()
        assert model(torch.rand(2, 3, 32, 32), tokens).shape == (2, 10)
        print("smoke ok", float(loss.detach()))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch24-image-text",
        config=vars(a),
    )
    train, val, test = loaders(a.data, batch=128)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    Path("results").mkdir(exist_ok=True)
    best = -1.0
    for e in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            loss = objective(model, augment(x), y, tokens)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            seen += len(x)
        val_acc = evaluate(model, val, tokens, device)
        swanlab.log(
            {
                "train/loss": total / seen,
                "val/text_prototype_accuracy": val_acc,
                "model/logit_scale": model.log_scale.exp().clamp(max=100).item(),
            },
            step=e,
        )
        print(e, total / seen, val_acc, flush=True)
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), "results/best.pth")
    model.load_state_dict(
        torch.load("results/best.pth", map_location=device, weights_only=True)
    )
    swanlab.log(
        {"test/text_prototype_accuracy": evaluate(model, test, tokens, device)},
        step=a.epochs + 1,
    )
    torch.save({"prompts": PROMPTS, "vocab": VOCAB}, "results/text_metadata.pth")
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

## 张量和多正例处理

图像编码器输出 128 维，经线性投影变为 64 维。文本先变成长度 32 的字符序列，0 为 padding；Transformer 的 key padding mask 排除 padding token，再对有效位置平均。可学习位置参数使字符顺序能够影响文本表示。

每批 B 张图对应十个互异文本原型，logits 形状 `[B,10]`。图像方向用真实类别做交叉熵；文本方向转置为 `[10,B]`，同类图片均分目标概率。如果某类在当前批次没有出现，不计算该文本行的损失。这样不需要假装每条重复描述都是一个独立负样本。

`log_scale` 控制相似度分布的尖锐程度，指数后的最大值截到 100，避免早期过大的 logits。看见 scale 增长不等于表征变好；最终仍看独立验证图像的分类表现。归一化向量让 scale 与向量长度分离，减少模型仅靠放大范数降低损失的途径。

## 从教学实验到真实 CLIP 应用

真实图文检索需要内容丰富的自然语言配对，CIFAR 类别短句不含颜色、关系和场景属性，无法教模型理解这些概念。修改提示词的结果也不能被当成大型 CLIP 的 prompt engineering 结论。官方 CLIP 的图像输入尺寸、归一化、BPE tokenizer、文本截断长度与本章不同，不能只替换权重文件。

在 SwanLab 查看 `val/text_prototype_accuracy` 与训练损失是否一致改善。先固定十条文本作为评估协议；如果用验证集调了提示词，最终测试只运行一次。训练时已出现所有十个类别，因此文件中明确使用“文本原型准确率”，没有把它写成零样本准确率。

保存的 `text_metadata.pth` 记录字符表与提示词。模型部署时必须沿用同一映射；字符 ID 改变会在维度正确的情况下产生错误语义，这是很隐蔽的推理问题。

## 有目的地改实验

1. **文本表达**：将 `a photo of a ...` 换成仅类别名，重新训练两组模型；比较相同标签预算下的表现。不能只在训练好的模型上加从未出现过的字符而不修改 tokenizer。
2. **去掉文本方向损失**：仅优化 `image_loss`，保持网络和数据不变。观察是否仍得到相近的分类效果，并思考本数据是否足以体现图文检索的价值。
3. **真正的跨类别评估设计**：明确划分训练类别和未见测试类别，并使用具有语义先验的预训练文本编码器。先写出协议，再实现；随机初始化文本编码器仅见六类短句，通常不足以支持开放词汇结论。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [CLIP 原始论文](https://proceedings.mlr.press/v139/radford21a.html)
- [CLIP 官方实现和预处理](https://github.com/openai/CLIP)
- [PyTorch TransformerEncoder](https://docs.pytorch.org/docs/2.7/generated/torch.nn.TransformerEncoder.html)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
