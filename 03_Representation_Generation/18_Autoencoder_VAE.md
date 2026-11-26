# 第 18 章　AutoEncoder 与 VAE：重建、压缩和生成

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch18_autoencoder_vae`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

把 3×32×32 图像压缩为 32 维向量，再恢复成图像。用同一个卷积编解码器切换 AE 与 VAE，观察“能重建”和“能从先验采样”是两个不同要求。最终得到重建网格、随机生成网格、验证 MSE/KL 曲线和可加载的权重。

AE 的目标是 $\|x-D(E(x))\|^2$。VAE 让编码器输出 $\mu,\log\sigma^2$，训练时计算 $z=\mu+\sigma\odot\epsilon$，其中 $\epsilon\sim N(0,I)$。代码中的 KL 为 $-\frac12\sum_j(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2)$。它约束潜变量分布；重建项则要求保留图像信息。

本实验用 MSE 对应固定方差高斯观测模型，KL 与每图重建平方误差的总和采用相同的像素归一化。验证时使用 $z=\mu$，因此 `val/loss` 是确定性的重建加 KL 代理指标，不是随机采样估计的严格 ELBO。比较不同教程的 beta 前必须检查归一化方式。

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


class Autoencoder(nn.Module):
    def __init__(self, latent=32, variational=True):
        super().__init__()
        self.variational = variational
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.mu = nn.Linear(128 * 4 * 4, latent)
        self.logvar = nn.Linear(128 * 4 * 4, latent)
        self.expand = nn.Linear(latent, 128 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def decode(self, z):
        return self.decoder(self.expand(z).view(-1, 128, 4, 4))

    def forward(self, x):
        h = self.encoder(x)
        mu = self.mu(h)
        logvar = self.logvar(h).clamp(-12, 12)
        z = mu
        if self.variational and self.training:
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        return self.decode(z), mu, logvar


def objective(model, x, beta):
    recon, mu, logvar = model(x)
    mse = (recon - x).square().flatten(1).mean(1).mean()
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
    # 除以像素数，使 beta 的定义与“每图求和后整体除像素数”一致。
    kl = kl / x[0].numel() if model.variational else kl * 0
    return mse + beta * kl, mse, kl


def epoch(model, loader, device, beta, optimizer=None):
    model.train(optimizer is not None)
    sums = torch.zeros(3, device=device)
    seen = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, _ in loader:
            x = x.to(device)
            loss, mse, kl = objective(model, x, beta)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            sums += torch.stack([loss.detach(), mse.detach(), kl.detach()]) * len(x)
            seen += len(x)
    return (sums / seen).cpu().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--model", choices=["ae", "vae"], default="vae")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = Autoencoder(a.latent, a.model == "vae").to(device)
    if a.smoke:
        torch.set_num_threads(1)
        loss, _, _ = objective(model, torch.rand(2, 3, 32, 32), a.beta)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(model.mu.weight.grad).all()
        assert model.decode(torch.zeros(2, a.latent)).shape == (2, 3, 32, 32)
        print("smoke ok", float(loss.detach()))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name="ch18-" + a.model,
        config=vars(a),
    )
    train, val, test = loaders(a.data)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    Path("results").mkdir(exist_ok=True)
    best = float("inf")
    fixed = next(iter(val))[0][:16].to(device)
    for e in range(1, a.epochs + 1):
        tr = epoch(model, train, device, a.beta, optimizer)
        va = epoch(model, val, device, a.beta)
        swanlab.log(
            {
                **{f"train/{k}": v for k, v in zip(["loss", "mse", "kl"], tr)},
                **{f"val/{k}": v for k, v in zip(["loss", "mse", "kl"], va)},
            },
            step=e,
        )
        print(e, tr, va, flush=True)
        if va[0] < best:
            best = va[0]
            torch.save(model.state_dict(), "results/best.pth")
        with torch.no_grad():
            recon = model(fixed)[0]
            save_grid(torch.cat([fixed, recon]), "results/reconstruction.png")
        swanlab.log(
            {"images/reconstruction": swanlab.Image("results/reconstruction.png")},
            step=e,
        )
    model.load_state_dict(
        torch.load("results/best.pth", map_location=device, weights_only=True)
    )
    result = epoch(model, test, device, a.beta)
    swanlab.log(
        {f"test/{k}": v for k, v in zip(["loss", "mse", "kl"], result)},
        step=a.epochs + 1,
    )
    if a.model == "vae":
        model.eval()
        with torch.no_grad():
            save_grid(
                model.decode(torch.randn(32, a.latent, device=device)),
                "results/samples.png",
            )
        swanlab.log(
            {"images/samples": swanlab.Image("results/samples.png")}, step=a.epochs + 1
        )
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke
python main.py --model ae --epochs 30 --device cuda:0
# 为下一组实验使用另一工作目录，以免覆盖 results。
python main.py --model vae --latent 32 --beta 1 --epochs 30 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 读懂这段实现

编码器经过三次 stride=2，把空间从 32 降到 16、8、4；最后张量 `[B,128,4,4]` 展平得到 2048 维。均值与对数方差各自是 `[B,32]`。对数方差截断仅用于抑制早期数值溢出，不是论文的必要步骤。解码器先恢复 4×4 空间，再用三层转置卷积回到 32×32；Sigmoid 对应输入的 `[0,1]` 像素范围。

`model.training` 决定是否采样，因此训练的重建通常比确定性验证更困难。不要只凭训练损失高于验证损失就判断数据泄漏。AE 分支不受 KL 约束，不能把随机正态向量必然解释成有效编码。VAE 的随机样本质量也不等于重建质量；两组图都要看。

## SwanLab 中怎样判断问题

`train/mse` 和 `val/mse` 持续分离说明过拟合；`kl` 很快接近零，同时所有重建接近平均颜色，可能出现潜变量利用不足。反过来，KL 很大而采样图混乱，说明编码空间与先验匹配较差。先看重建的物体布局，再看纹理；MSE 容易产生平滑图像，本实验不把纹理模糊全部归因于训练不足。

重建图前 16 张是输入，后 16 张是对应输出，按行读取时注意顺序。检查保存模型可在同样参数下重新构造 `Autoencoder`，加载 `results/best.pth` 并调用 `eval()`。AE/VAE、latent 值必须与训练时一致，否则权重形状不同。

## 有目的地改实验

1. **潜空间容量**：分别设 `--latent 8`、32、128，其余一致。比较验证 MSE、KL 和随机采样图，不只比较训练损失。容量大可能重建更好，却不自动得到更有结构的潜空间。
2. **正则化强度**：用 `--beta 0.1`、1、4。在相同像素归一化下比较；预测 beta 增大通常更强调先验匹配，之后用结果检验。
3. **降噪任务**：在 `objective` 中给模型的输入加 `0.1*torch.randn_like(x)` 并 clamp 到 `[0,1]`，但 MSE 的目标仍是原始 `x`。验证和可视化也给同样强度的噪声；不要误把噪声图作为重建目标。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [VAE 原始论文](https://arxiv.org/abs/1312.6114)
- [PyTorch：概率分布与重参数采样](https://docs.pytorch.org/docs/2.7/distributions.html)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
