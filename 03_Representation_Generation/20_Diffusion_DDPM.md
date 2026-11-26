# 第 20 章　Diffusion 与 DDPM：逐步加噪和逐步生成

> 应用型完整章节。独立工作目录建议 `/root/CxW/ch20_diffusion_ddpm`。代码按文件名保存后直接运行；所有依赖的本地文件均在本章给出。

## 本章要完成什么

训练一个接收噪声图与时间步的小型 U-Net，预测加入图像的高斯噪声；再从纯噪声出发逐步生成 CIFAR-10 图像。主实验完整实现 DDPM 的加噪、噪声预测损失与随机反向采样。网络仅有两个空间尺度，采用教学容量，未实现论文的大型 U-Net、EMA 和完整训练预算。

令 $\alpha_t=1-\beta_t$，$\bar\alpha_t=\prod_{s\le t}\alpha_s$。任意时间步可直接采样 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$，无需在训练中真的执行前面所有加噪步骤。网络最小化 $\|\epsilon-\epsilon_\theta(x_t,t)\|^2$。

代码使用反向均值 $\mu_\theta=(x_t-\beta_t\epsilon_\theta/\sqrt{1-\bar\alpha_t})/\sqrt{\alpha_t}$ 与后验方差 $\tilde\beta_t=\beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$。最后一步不再加噪。索引从零开始，数学中的第一步对应代码下标 0。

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
import math
import torch
from torch import nn
from torch.nn import functional as F
from data import loaders, save_grid


class TimeEmbedding(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        freq = torch.exp(
            -math.log(10000)
            * torch.arange(self.dim // 2, device=t.device)
            / (self.dim // 2 - 1)
        )
        phase = t.float()[:, None] * freq[None]
        return self.mlp(torch.cat([phase.sin(), phase.cos()], 1))


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, cout)
        self.time = nn.Linear(64, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = F.silu(self.norm1(self.conv1(x))) + self.time(t)[:, :, None, None]
        h = self.norm2(self.conv2(F.silu(h)))
        return F.silu(h + self.skip(x))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = TimeEmbedding()
        self.down = Block(3, 32)
        self.middle = Block(32, 64)
        self.up = Block(96, 32)
        self.out = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, x, t):
        t = self.time(t)
        skip = self.down(x, t)
        h = self.middle(F.avg_pool2d(skip, 2), t)
        h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
        return self.out(self.up(torch.cat([skip, h], 1), t))


class Diffusion:
    def __init__(self, steps, device):
        self.steps = steps
        self.beta = torch.linspace(1e-4, 0.02, steps, device=device)
        self.alpha = 1 - self.beta
        self.bar = self.alpha.cumprod(0)
        prev = torch.cat([torch.ones(1, device=device), self.bar[:-1]])
        self.posterior_var = self.beta * (1 - prev) / (1 - self.bar)

    def loss(self, model, x, generator=None):
        b = len(x)
        t = torch.randint(self.steps, (b,), device=x.device, generator=generator)
        noise = torch.randn(x.shape, device=x.device, generator=generator)
        bar = self.bar[t][:, None, None, None]
        noisy = bar.sqrt() * x + (1 - bar).sqrt() * noise
        return F.mse_loss(model(noisy, t), noise)

    @torch.inference_mode()
    def sample(self, model, n, device):
        model.eval()
        x = torch.randn(n, 3, 32, 32, device=device)
        for i in range(self.steps - 1, -1, -1):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            eps = model(x, t)
            mean = (x - self.beta[i] / (1 - self.bar[i]).sqrt() * eps) / self.alpha[
                i
            ].sqrt()
            x = (
                mean
                if i == 0
                else mean + self.posterior_var[i].sqrt() * torch.randn_like(x)
            )
        return (x.clamp(-1, 1) + 1) / 2


@torch.inference_mode()
def evaluate(model, diffusion, loader, device):
    model.eval()
    total = 0.0
    seen = 0
    gen = torch.Generator(device=device).manual_seed(1234)
    for x, _ in loader:
        x = x.to(device) * 2 - 1
        total += diffusion.loss(model, x, gen).item() * len(x)
        seen += len(x)
    return total / seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    torch.manual_seed(42)
    device = "cpu" if a.smoke else a.device
    model = Denoiser().to(device)
    diff = Diffusion(8 if a.smoke else a.steps, device)
    if a.smoke:
        torch.set_num_threads(1)
        loss = diff.loss(model, torch.rand(2, 3, 32, 32) * 2 - 1)
        loss.backward()
        image = diff.sample(model, 2, device)
        assert torch.isfinite(loss) and torch.isfinite(image).all()
        assert torch.isfinite(model.out.weight.grad).all()
        print("smoke ok", float(loss.detach()), image.shape)
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial", experiment_name="ch20-ddpm", config=vars(a)
    )
    train, val, test = loaders(a.data, batch=64)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    Path("results").mkdir(exist_ok=True)
    best = float("inf")
    for e in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for x, _ in train:
            x = x.to(device) * 2 - 1
            loss = diff.loss(model, x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
            seen += len(x)
        val_loss = evaluate(model, diff, val, device)
        swanlab.log(
            {"train/noise_mse": total / seen, "val/noise_mse": val_loss}, step=e
        )
        print(e, total / seen, val_loss, flush=True)
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), "results/best.pth")
        if e % 5 == 0 or e == a.epochs:
            save_grid(diff.sample(model, 16, device), "results/samples.png")
            swanlab.log(
                {"images/samples": swanlab.Image("results/samples.png")}, step=e
            )
    model.load_state_dict(
        torch.load("results/best.pth", map_location=device, weights_only=True)
    )
    swanlab.log(
        {"test/noise_mse": evaluate(model, diff, test, device)}, step=a.epochs + 1
    )
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
python main.py --smoke
python main.py --epochs 50 --steps 1000 --device cuda:0
```

`--smoke` 使用合成小张量，仅验证前向、损失和反向传播能执行、梯度有限；它不是经典数据集上的训练结果，也不是准确率保证。正式命令才读取真实数据并上传 SwanLab。若使用 CPU，把设备参数改为 `--device cpu`。BW/ROCm 适配的 PyTorch 仍通常通过 `cuda:0` 访问；以平台实际可见设备为准。

## 时间条件为什么必需

相同像素值可能来自轻度噪声的原图，也可能来自高度噪声的另一张图。时间嵌入告诉模型当前信噪比。代码把正弦余弦编码投影为每个通道的偏置，加到卷积特征中；它不是直接把整数 t 当成类别标签。

主网络输出 `[B,3,32,32]`，没有 Sigmoid，因为高斯噪声没有 `[0,1]` 范围限制。GroupNorm 不依赖 batch 统计，较小 batch 下也可正常运行。跳跃连接把浅层空间细节送给解码器；它的作用和将输出直接裁剪为图像范围不同。

默认 1000 步线性 beta 的终点能使前向过程充分接近噪声。不能把 `--steps` 随意降到几十，同时保留相同 beta 范围并声称得到等价快速采样：那会改变最终信噪比。烟测用 8 步只是检查采样代码。若研究少步采样，应另外实现合适的噪声日程或 DDIM，并固定训练过程比较。

## 曲线与图像的关系

验证函数固定随机生成器，使每轮在相同验证样本上取相同时间步与噪声，减少曲线波动。`val/noise_mse` 比训练目标更平滑，但它仍不是 FID；不同时间步的误差对感知质量贡献并不相同。建议额外按 t 分桶统计 MSE，再观察生成图的结构和纹理。

采样含 1000 次网络前向，可能比一轮验证更慢，因此代码每 5 轮采样一次。采样在 inference mode 下运行，不会建立巨大的梯度图。如果显存不足，先把样本数量 16 改成 4，再调整训练 batch；不必改训练分辨率来掩盖问题。

## 有目的地改实验

1. **时间消融**：在 `Denoiser.forward` 中把时间嵌入改为全零，保持网络和训练预算不变。检查不同时间噪声 MSE，而非只看平均值。
2. **网络容量**：将通道 32/64 改为 64/128，同时把 up 输入 96 改为 192，GroupNorm 的 8 组保持通道可整除。记录真实参数量、验证损失和采样耗时。
3. **检查前向终点**：训练前打印 `diff.bar[-1].item()`，绘制 t=0、249、499、999 的加噪图；判断终点是否接近噪声，再设计新日程。

## 结果记录与验收

先运行冒烟检查，再用默认配置完成真实训练。每次只更改一个关键变量，并给该实验独立目录，避免覆盖模型与图像。至少保留运行参数、随机种子、训练日志、验证曲线和最终预测样例；比较速度时用相同设备、输入尺寸与精度模式。本文不预填准确率或耗时，所有结果应来自自己的运行。

验收时同时检查数值和应用结果：损失必须有限，输出形状与标签约定一致，保存权重能重新加载，预测必须来自 `eval()` 模式。若仅有训练损失改善而验证指标退化，应回到数据划分、目标函数和模型容量检查原因。不要通过反复观察测试集来选择超参数。

## 参考资料

- [DDPM 原始论文](https://arxiv.org/abs/2006.11239)
- [作者的 DDPM 实现](https://github.com/hojonathanho/diffusion)
- [改进 DDPM 论文](https://arxiv.org/abs/2102.09672)
- [SwanLab：实验记录与硬件监控 FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
