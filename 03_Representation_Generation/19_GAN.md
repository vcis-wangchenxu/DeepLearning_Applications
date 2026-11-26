# 第 19 章　GAN：从噪声生成 CIFAR-10 图像

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch19_gan`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

实现一个面向 32×32 图像的 DCGAN 型生成器和判别器，完整交替训练，记录固定噪声生成图。学习重点是两套优化器、真实/生成图的梯度边界、模式坍塌诊断和生成模型的评估边界。结构沿用卷积生成对抗网络的主要设计，容量和图像大小针对本课程调整，不声明复现论文分数。

判别器输出的是未经过 Sigmoid 的 logits。使用 $\operatorname{softplus}(-D(x))+\operatorname{softplus}(D(G(z)))$ 更新判别器，使用 $\operatorname{softplus}(-D(G(z)))$ 更新生成器。这是常用非饱和生成器目标；它与判别器的目标不是同一个数值。生成器梯度必须经过判别器的计算图，但更新生成器时不改变判别器权重。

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

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from data import loaders, save_grid


class Generator(nn.Module):
    def __init__(self, zdim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(zdim, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 3, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 1, 4),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x).flatten()


def initialize(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    if isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1, 0.02)
        nn.init.zeros_(m.bias)


def update(g, d, real, go, do, zdim):
    b = real.size(0)
    device = real.device
    d.train()
    d.requires_grad_(True)
    g.train()
    do.zero_grad(set_to_none=True)
    fake = g(torch.randn(b, zdim, 1, 1, device=device))
    real_logits = d(real)
    fake_logits = d(fake.detach())
    dl = F.softplus(-real_logits).mean() + F.softplus(fake_logits).mean()
    dl.backward()
    do.step()
    # 冻结判别器参数与 BN 统计量，仍保留对输入的梯度。
    d.requires_grad_(False)
    d.eval()
    go.zero_grad(set_to_none=True)
    generated = g(torch.randn(b, zdim, 1, 1, device=device))
    gl = F.softplus(-d(generated)).mean()
    gl.backward()
    go.step()
    return {
        "d_loss": dl.item(),
        "g_loss": gl.item(),
        "real_score": real_logits.sigmoid().mean().item(),
        "fake_score": fake_logits.sigmoid().mean().item(),
    }


@torch.inference_mode()
def assess(g, d, loader, device, zdim):
    g.eval()
    d.eval()
    total = 0.0
    n = 0
    for x, _ in loader:
        x = x.to(device) * 2 - 1
        total += d(x).sigmoid().sum().item()
        n += len(x)
    generated = (g(torch.randn(128, zdim, 1, 1, device=device)) + 1) / 2
    # 仅是像素多样性诊断，不能作为 FID 或语义多样性。
    diversity = generated.std(dim=0).mean().item()
    return total / n, diversity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--zdim", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    g = Generator(a.zdim).to(device)
    d = Discriminator().to(device)
    g.apply(initialize)
    d.apply(initialize)
    go = torch.optim.Adam(g.parameters(), lr=a.lr, betas=(0.5, 0.999))
    do = torch.optim.Adam(d.parameters(), lr=a.lr, betas=(0.5, 0.999))
    if a.smoke:
        torch.set_num_threads(1)
        result = update(g, d, torch.rand(4, 3, 32, 32) * 2 - 1, go, do, a.zdim)
        assert all(torch.isfinite(torch.tensor(v)) for v in result.values())
        assert torch.isfinite(g.net[0].weight.grad).all()
        print("smoke ok", result)
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial", experiment_name="ch19-dcgan", config=vars(a)
    )
    train, val, _ = loaders(a.data, batch=64)
    Path("results").mkdir(exist_ok=True)
    fixed = torch.randn(32, a.zdim, 1, 1, device=device)
    for e in range(1, a.epochs + 1):
        sums = {k: 0.0 for k in ["d_loss", "g_loss", "real_score", "fake_score"]}
        seen = 0
        for x, _ in train:
            metrics = update(g, d, x.to(device) * 2 - 1, go, do, a.zdim)
            for k, v in metrics.items():
                sums[k] += v * len(x)
            seen += len(x)
        score, diversity = assess(g, d, val, device, a.zdim)
        record = {f"train/{k}": v / seen for k, v in sums.items()}
        record.update({"val/real_score": score, "sample/pixel_std": diversity})
        with torch.inference_mode():
            save_grid((g(fixed) + 1) / 2, "results/samples.png")
        swanlab.log(
            {**record, "images/fixed_noise": swanlab.Image("results/samples.png")},
            step=e,
        )
        print(e, record, flush=True)
        torch.save({"g": g.state_dict(), "d": d.state_dict()}, "results/last.pth")
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke
python main.py --epochs 50 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 梯度和图像范围

真实图像由 `[0,1]` 转为 `[-1,1]`，与生成器末尾 Tanh 对齐；保存图像时再做 `(x+1)/2`。如果忘记真实数据变换，判别器可能只靠数值范围区分真假，导致生成器学习无效特征。

更新 D 时，`fake.detach()` 切断到 G 的梯度。更新 G 时，`requires_grad_(False)` 只冻结 D 参数，并没有阻止损失对生成图像求导；因此不能把整个判别器前向放进 `no_grad()`。此外 D 的 BatchNorm 在此时改为 eval，避免只用生成图更新其统计量；下一轮 D 更新恢复 train。

生成器先产生 4×4 特征，再扩大到 8、16、32。转置卷积可能产生棋盘状纹理；这是可以检验的结构问题，可用最近邻上采样加普通卷积比较。两个网络都不是分类器，不能把判别器验证正确率当成生成质量的唯一目标。

## 在 SwanLab 观察什么

固定噪声网格让每个位置对应同一 latent，便于观察结构如何逐渐形成。另一个诊断量 `sample/pixel_std` 是生成样本在像素维度的平均标准差：接近零常说明样本高度相似，但高标准差也可能只是噪声，因此它不是 FID。

若 D 对真实样本和生成样本的分数都约 0.5，可能是对抗平衡，也可能是 D 没有学会任务，必须结合图像判断。G loss 变小而图片越来越相似可能是模式坍塌。代码保存最后一轮，不使用“G loss 最小”选最佳图像生成器。正式比较应固定训练预算，另行采用标准特征提取器和同样样本量计算 FID/KID；本章不伪装提供这两个指标。

原始测试集未参与训练或选择。无监督训练仍需防止偷偷加入测试图片，因为那会改变基准定义。

## 有目的地改实验

1. **更新平衡**：保持 G 学习率不变，把 D 学习率改为原来一半，并记录固定噪声图。只改变判别器的优化器参数，避免同时改网络容量。
2. **上采样伪影**：把 G 中后三个转置卷积替换为 `nn.Upsample(scale_factor=2, mode="nearest")` 后接 `nn.Conv2d(...,3,padding=1)`；对应通道数保持不变。比较细小网格纹理及训练时间。
3. **潜变量变化**：使用 `--zdim 32` 和 128 比较。维度增大不自动增加类别覆盖，仍需观察多批独立噪声的生成结果。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [GAN 原始论文](https://arxiv.org/abs/1406.2661)
- [DCGAN 原始论文](https://arxiv.org/abs/1511.06434)
- [PyTorch 官方 DCGAN 教程](https://docs.pytorch.org/tutorials/beginner/dcgan_faces_tutorial.html)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
