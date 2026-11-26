# 第 51 章　World Models：VAE、MDN-RNN 与控制器

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 51.1 本章要解决什么问题

本章把环境建模拆成三段：VAE 编码当前观测，MDN-RNN 预测潜变量分布，线性控制器根据潜变量和记忆输出动作。主实验使用 Pendulum 的低维状态，完整训练这三个部分，并在真实环境检查控制器。

为了避免图像渲染依赖和长时间卷积训练，本章 VAE 重建三维状态而非像素；控制器使用简单的交叉熵参数搜索，不是原文 CMA-ES。保留的是“表示—记忆—控制”分阶段流程和混合分布建模，不把此低维实验称为 CarRacing/VizDoom 复现。

## 51.2 先看数据与必要原理

### 两种随机分布不要混淆

VAE 后验 \(q(z|o)=N(\mu,\sigma^2)\) 用重参数采样训练，重建损失与标准正态 KL 同时优化。MDN-RNN 则预测

\[
p(z_{t+1}|z_t,a_t,h_t)=\sum_{k=1}^{K}\pi_k N(z_{t+1};\mu_k,\Sigma_k).
\]

它的损失是混合密度负 log-likelihood，需要 `logsumexp(log_pi + component_log_prob)`，不能把各高斯均值平均后再做单高斯 NLL。GRU 隐状态 `[B,64]` 压缩历史；潜变量 `[B,2]`；线性控制器输入 `[B,66]`。

VAE 先训练并冻结，再生成 MDN 的训练表示。控制器搜索时冻结 VAE 与 MDN。世界模型内奖励由解码后的状态代入已知 Pendulum 奖励计算，因此这是已知奖励的教学设定。真实闭环每步重新编码真实观测，并推进 RNN 记忆；不能用上一帧想象的潜变量替代真实观测。

## 51.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch51
cd /root/CxW/dl_ch51
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 51.4 完整代码：按顺序保存文件

### 文件：`common.py`

<!-- file: common.py -->
```python
import argparse


import json


import random


from pathlib import Path


import numpy as np


import torch


from torch import nn


import torch.nn.functional as F


def args_for(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--variant", default="default")
    a = p.parse_args()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.smoke:
        a.device = "cpu"
        torch.set_num_threads(1)
    return a


def mlp(nin, nout, width=128):
    return nn.Sequential(
        nn.Linear(nin, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, nout),
    )


def start_log(chapter, args):
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name=f"ch{chapter:02d}-{args.variant}-s{args.seed}",
        config=vars(args),
    )
    return swanlab


def save_metrics(metrics):
    Path("metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))


def check_loss(loss, model):
    assert torch.isfinite(loss).all(), "loss contains NaN/Inf"
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients"
    assert all(torch.isfinite(g).all() for g in grads), "gradient contains NaN/Inf"
    print("SMOKE OK", float(loss.detach()))


def make_env(name, seed):
    import gymnasium as gym

    env = gym.make(name)
    env.action_space.seed(seed)
    return env


def collect_pendulum(episodes, seed):
    """Store complete fixed-length trajectories, never concatenate across resets."""
    env = make_env("Pendulum-v1", seed)
    trajectories = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        observations, actions, rewards = [obs.copy()], [], []
        while True:
            action = env.action_space.sample()
            nxt, reward, terminated, truncated, _ = env.step(action)
            observations.append(nxt.copy())
            actions.append(action.copy())
            rewards.append(reward)
            obs = nxt
            if terminated or truncated:
                break
        trajectories.append(
            (
                np.asarray(observations, np.float32),
                np.asarray(actions, np.float32),
                np.asarray(rewards, np.float32),
            )
        )
    env.close()
    return trajectories


def split_trajectories(trajectories):
    n = len(trajectories)
    assert n >= 10, "at least 10 complete trajectories"
    a, b = int(n * 0.7), int(n * 0.85)
    return trajectories[:a], trajectories[a:b], trajectories[b:]


def flatten_transitions(trajectories, device):
    s = np.concatenate([t[0][:-1] for t in trajectories])
    a = np.concatenate([t[1] for t in trajectories])
    ns = np.concatenate([t[0][1:] for t in trajectories])
    r = np.concatenate([t[2] for t in trajectories])
    return [torch.tensor(x, device=device) for x in (s, a, ns, r)]


def sequence_batch(trajectories, batch, length, device):
    obs, actions, rewards = [], [], []
    for _ in range(batch):
        o, a, r = random.choice(trajectories)
        start = random.randrange(len(a) - length + 1)
        obs.append(o[start : start + length + 1])
        actions.append(a[start : start + length])
        rewards.append(r[start : start + length])
    return [torch.tensor(np.asarray(x), device=device) for x in (obs, actions, rewards)]
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Normal
from common import args_for, mlp, start_log, save_metrics, check_loss, make_env
from common import (
    collect_pendulum,
    split_trajectories,
    flatten_transitions,
    sequence_batch,
)


class VAE(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.enc = mlp(3, 4, 64)
        self.dec = mlp(2, 3, 64)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def encode(self, o):
        mu, lv = self.enc((o - self.mean) / self.std).chunk(2, -1)
        return mu, lv.clamp(-8, 2)

    def decode(self, z):
        return self.dec(z) * self.std + self.mean

    def loss(self, o):
        mu, lv = self.encode(o)
        z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
        reconstruction = F.mse_loss(self.dec(z), (o - self.mean) / self.std)
        kl = 0.5 * (mu.square() + lv.exp() - 1 - lv).sum(-1).mean()
        return reconstruction + 0.01 * kl


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(3, 64)
        self.head = nn.Linear(64, 25)

    def forward(self, z, a, h):
        h = self.gru(torch.cat([z, a / 2], -1), h)
        out = self.head(h)
        logpi = out[:, :5].log_softmax(-1)
        mu = out[:, 5:15].reshape(-1, 5, 2)
        logstd = out[:, 15:].reshape(-1, 5, 2).clamp(-5, 1)
        return h, logpi, mu, logstd

    def sequence_loss(self, z, a):
        h = torch.zeros(z.size(0), 64, device=z.device)
        loss = 0.0
        for t in range(a.size(1)):
            h, logpi, mu, logstd = self(z[:, t], a[:, t], h)
            logp = Normal(mu, logstd.exp()).log_prob(z[:, t + 1, None]).sum(-1)
            loss = loss - torch.logsumexp(logpi + logp, -1).mean()
        return loss / a.size(1)


@torch.no_grad()
def controller_score(weights, vae, memory, starts, horizon=30):
    population = weights.size(0)
    particles = starts.size(0)
    z = vae.encode(starts)[0].repeat(population, 1)
    h = torch.zeros(population * particles, 64, device=z.device)
    w = weights[:, :66].repeat_interleave(particles, 0)
    b = weights[:, 66:].repeat_interleave(particles, 0)
    total = torch.zeros(population * particles, device=z.device)
    for t in range(horizon):
        action = 2 * (torch.cat([z, h], -1).mul(w).sum(-1, keepdim=True) + b).tanh()
        obs = vae.decode(z)
        angle = torch.atan2(obs[:, 1], obs[:, 0])
        total += (0.99**t) * (
            -angle.square() - 0.1 * obs[:, 2].square() - 0.001 * action[:, 0].square()
        )
        h, lp, mu, ls = memory(z, action, h)
        component = torch.multinomial(lp.exp(), 1).squeeze(1)
        row = torch.arange(len(z), device=z.device)
        z = mu[row, component] + ls[row, component].exp() * torch.randn_like(z)
    return total.view(population, particles).mean(1)


@torch.no_grad()
def real_score(weights, vae, memory, device, seeds):
    env = make_env("Pendulum-v1", 0)
    returns = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        h = torch.zeros(1, 64, device=device)
        total = 0.0
        while True:
            z = vae.encode(torch.tensor(obs, device=device)[None])[0]
            action = (
                2 * (torch.cat([z, h], -1) @ weights[:66, None] + weights[66]).tanh()
            )
            h, _, _, _ = memory(z, action, h)
            obs, r, term, trunc, _ = env.step(action[0].cpu().numpy())
            total += r
            if term or trunc:
                break
        returns.append(total)
    env.close()
    return returns


def main():
    args = args_for("VAE MDN-RNN controller")
    device = torch.device(args.device)
    if args.smoke:
        vae = VAE(torch.zeros(3), torch.ones(3))
        memory = Memory()
        check_loss(vae.loss(torch.randn(8, 3)), vae)
        check_loss(
            memory.sequence_loss(torch.randn(4, 6, 2), torch.randn(4, 5, 1)), memory
        )
        scores = controller_score(
            torch.randn(4, 67) * 0.1, vae, memory, torch.randn(2, 3), horizon=3
        )
        assert torch.isfinite(scores).all()
        return
    train, val, test = split_trajectories(collect_pendulum(args.episodes, args.seed))
    data = flatten_transitions(train, device)[0]
    validation = flatten_transitions(val, device)[0]
    vae = VAE(data.mean(0), data.std(0).clamp_min(1e-4)).to(device)
    memory = Memory().to(device)
    log = start_log(51, args)
    optimizer = torch.optim.Adam(vae.parameters(), lr=1e-3)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        for _ in range(30):
            idx = torch.randint(len(data), (256,), device=device)
            loss = vae.loss(data[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            v = vae.loss(validation).item()
        log.log({"vae/train": loss.item(), "vae/val": v}, step=epoch)
        if v < best:
            best = v
            torch.save(vae.state_dict(), "vae.pth")
    vae.load_state_dict(torch.load("vae.pth", map_location=device, weights_only=True))
    vae.requires_grad_(False)
    vae.eval()
    optimizer = torch.optim.Adam(memory.parameters(), lr=1e-3)
    best = float("inf")
    vo, va, _ = sequence_batch(val, 64, 16, device)
    with torch.no_grad():
        vz = vae.encode(vo)[0]
    for epoch in range(1, args.epochs + 1):
        for _ in range(30):
            obs, action, _ = sequence_batch(train, 32, 16, device)
            with torch.no_grad():
                z = vae.encode(obs)[0]
            loss = memory.sequence_loss(z, action)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(memory.parameters(), 10.0)
            optimizer.step()
        with torch.no_grad():
            v = memory.sequence_loss(vz, va).item()
        log.log(
            {"memory/train_nll": loss.item(), "memory/val_nll": v},
            step=args.epochs + epoch,
        )
        if v < best:
            best = v
            torch.save(memory.state_dict(), "memory.pth")
    memory.load_state_dict(
        torch.load("memory.pth", map_location=device, weights_only=True)
    )
    memory.eval()
    mean = torch.zeros(67, device=device)
    std = torch.full_like(mean, 0.3)
    best_real = -float("inf")
    for iteration in range(20):
        candidates = mean + std * torch.randn(64, 67, device=device)
        starts = data[torch.randint(len(data), (4,), device=device)]
        scores = controller_score(candidates, vae, memory, starts)
        elite = candidates[scores.topk(8).indices]
        mean = elite.mean(0)
        std = elite.std(0).clamp_min(0.02)
        returns = real_score(mean, vae, memory, device, range(1000, 1003))
        score = float(np.mean(returns))
        log.log(
            {
                "controller/imagined_return": float(scores.mean()),
                "val/real_return": score,
            },
            step=2 * args.epochs + iteration + 1,
        )
        if score > best_real:
            best_real = score
            torch.save(mean.cpu(), "controller.pth")
    weights = torch.load("controller.pth", map_location=device, weights_only=True)
    returns = real_score(weights, vae, memory, device, range(2000, 2010))
    to, ta, _ = sequence_batch(test, 64, 16, device)
    with torch.no_grad():
        test_nll = memory.sequence_loss(vae.encode(to)[0], ta).item()
    metrics = {
        "test_return_mean": float(np.mean(returns)),
        "returns": returns,
        "test_memory_nll": test_nll,
    }
    save_metrics(metrics)
    print(metrics)
    log.log(
        {"test/return_mean": metrics["test_return_mean"], "test/memory_nll": test_nll},
        step=2 * args.epochs + 21,
    )
    log.finish()


if __name__ == "__main__":
    main()
```

## 51.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

控制器在想象模型内优化，真实验证仅用于选择候选，最终测试采用新的初始种子。重建较好的 VAE 也可能丢失影响控制的细节；本章需同时看重建、潜变量 NLL 与真实回报。该分阶段方案的任何一段不足都会传到后段。

## 51.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 51.7 对照实验：每次只改变一个因素

- **去掉记忆：** 控制器输入仅用 z，把权重向量从 67 改为 3，并同步修改搜索与真实评估。比较是否历史记忆有帮助；Pendulum 完整状态已含角速度，记忆优势可能不大。
- **混合分量：** K=5 改为 K=1，连同 head 维数、切片和 reshape 一起修改。比较验证 NLL 和真实控制，模型密度更灵活未必带来更好的控制。
- **模型内外差距：** 记录每轮参数搜索的 imagined return 和真实验证回报。两者方向相反时，优先考虑模型被控制器利用，而不是增加更多搜索轮数。

## 51.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 51.9 原始论文与官方资料

- [World Models 原论文与交互演示](https://worldmodels.github.io/)
- [World Models 论文](https://arxiv.org/abs/1803.10122)
- [原作者代码](https://github.com/hardmaru/WorldModelsExperiments)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
