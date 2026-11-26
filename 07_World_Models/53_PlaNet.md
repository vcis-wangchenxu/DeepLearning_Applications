# 第 53 章　PlaNet：在潜空间中滚动规划

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 53.1 本章要解决什么问题

这一章给 RSSM 配上 CEM 动作序列规划。输入仅是 Pendulum 的角度观测，GRU 记忆推断隐藏运动状态；每个候选动作序列在潜空间前进，并使用学习到的奖励头评分。

主实验包含独立收集数据、训练 RSSM、验证选模、真实环境闭环 CEM 和最终回报。为控制计算量，规划使用先验均值轨迹；没有实现 latent overshooting、多粒子风险传播或原文像素编码。它是 PlaNet 核心流程的低维教学实现，完整论文设置需参考原始代码。

## 53.2 先看数据与必要原理

### 为什么规划不需要重建每一帧

只要潜变量保留对动作后果和奖励重要的信息，就可以在 \((h,z)\) 上预测奖励。CEM 优化 \(\sum_t\gamma^t\hat r_t\)，不需要在每个规划节点解码成图像。本例 decoder 仍在训练时提供表征学习信号，但不参与 CEM 的打分路径。

每次环境 step 后，用刚收到的新观测走 posterior 更新；候选未来则全部走 prior。两条路径的区别是可用信息，不是两套独立的物理系统。若只规划一次再执行整段动作，就不再是本章的模型预测控制。

先验均值规划忽略潜变量分布的多峰性和不确定性，它节省计算，但可能偏爱“平均后看起来好”的轨迹。真实控制性能应与模型验证损失一起检查。部分可观测设置下，episode reset 时必须清空 h、z，不能把上一条轨迹记忆带到下一条。

## 53.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch53
cd /root/CxW/dl_ch53
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 53.4 完整代码：按顺序保存文件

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


def sequence_batch(trajectories, batch, length, device):
    obs, actions, rewards = [], [], []
    for _ in range(batch):
        o, a, r = random.choice(trajectories)
        start = random.randrange(len(a) - length + 1)
        obs.append(o[start : start + length + 1])
        actions.append(a[start : start + length])
        rewards.append(r[start : start + length])
    return [torch.tensor(np.asarray(x), device=device) for x in (obs, actions, rewards)]


class RSSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(8 + 1, 64)
        self.prior = mlp(64, 16, 64)
        self.posterior = mlp(64 + 2, 16, 64)
        self.decoder = mlp(72, 2, 64)
        self.reward = mlp(72, 1, 64)

    def stats(self, out):
        mean, raw = out.chunk(2, -1)
        std = F.softplus(raw) + 0.1
        return torch.distributions.Normal(mean, std)

    def initial(self, obs):
        h = torch.zeros(obs.size(0), 64, device=obs.device)
        q = self.stats(self.posterior(torch.cat([h, obs[:, :2]], -1)))
        return h, q.mean

    def step(self, h, z, action, next_obs=None, sample=True):
        h = self.gru(torch.cat([z, action / 2], -1), h)
        p = self.stats(self.prior(h))
        q = (
            p
            if next_obs is None
            else self.stats(self.posterior(torch.cat([h, next_obs[:, :2]], -1)))
        )
        z = q.rsample() if sample else q.mean
        feature = torch.cat([h, z], -1)
        reconstruction = self.decoder(feature)
        reward = self.reward(feature).squeeze(-1) * 10
        return h, z, p, q, reconstruction, reward

    def loss(self, obs, actions, rewards):
        h, z = self.initial(obs[:, 0])
        recon_loss = 0.0
        reward_loss = 0.0
        kl_loss = 0.0
        for t in range(actions.size(1)):
            h, z, p, q, reconstruction, reward = self.step(
                h, z, actions[:, t], obs[:, t + 1]
            )
            recon_loss = recon_loss + F.mse_loss(reconstruction, obs[:, t + 1, :2])
            reward_loss = reward_loss + F.mse_loss(reward / 10, rewards[:, t] / 10)
            kl = torch.distributions.kl_divergence(q, p).sum(-1)
            kl_loss = kl_loss + kl.clamp_min(1.0).mean()
        length = actions.size(1)
        total = (recon_loss + reward_loss + 0.1 * kl_loss) / length
        return total, {
            "reconstruction": float(recon_loss.detach() / length),
            "reward": float(reward_loss.detach() / length),
            "kl": float(kl_loss.detach() / length),
        }


def train_rssm(model, train, val, args, log):
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    validation = sequence_batch(val, 64, 20, args.device)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for _ in range(30):
            batch = sequence_batch(train, 32, 20, args.device)
            loss, parts = model.loss(*batch)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            v, _ = model.loss(*validation)
        metrics = {"train/" + k: value for k, value in parts.items()}
        metrics["val/rssm_loss"] = float(v)
        log.log(metrics, step=epoch)
        if float(v) < best:
            best = float(v)
            torch.save(model.state_dict(), "rssm.pth")
    model.load_state_dict(
        torch.load("rssm.pth", map_location=args.device, weights_only=True)
    )
    return best


@torch.no_grad()
def rssm_rollout_error(model, trajectories, device, horizon=15, burnin=5):
    obs, a, r = sequence_batch(trajectories, 64, burnin + horizon, device)
    h, z = model.initial(obs[:, 0])
    for t in range(burnin):
        h, z, _, _, _, _ = model.step(h, z, a[:, t], obs[:, t + 1], sample=False)
    errors = []
    for t in range(burnin, burnin + horizon):
        h, z, _, _, prediction, _ = model.step(h, z, a[:, t], sample=False)
        errors.append(float((prediction - obs[:, t + 1, :2]).square().mean()))
    return errors


@torch.no_grad()
def latent_cem(model, h, z, horizon=15, candidates=64):
    mean = torch.zeros(horizon, 1, device=h.device)
    std = torch.ones_like(mean) * 1.5
    for _ in range(3):
        plans = (
            mean + std * torch.randn(candidates, horizon, 1, device=h.device)
        ).clamp(-2, 2)
        hs = h.expand(candidates, -1).clone()
        zs = z.expand(candidates, -1).clone()
        scores = torch.zeros(candidates, device=h.device)
        for t in range(horizon):
            hs, zs, _, _, _, reward = model.step(hs, zs, plans[:, t], sample=False)
            scores += (0.99**t) * reward
        elite = plans[scores.topk(max(4, candidates // 8)).indices]
        mean = elite.mean(0)
        std = elite.std(0).clamp_min(0.05)
    return mean[0:1]


@torch.no_grad()
def score_rssm_controller(model, device, seeds, horizon=15, actor=None):
    env = make_env("Pendulum-v1", 0)
    returns = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        h, z = model.initial(torch.tensor(obs, device=device)[None])
        total = 0.0
        while True:
            if actor is None:
                action = latent_cem(model, h, z, horizon)
            else:
                action = actor(torch.cat([h, z], -1))[0]
            obs, r, term, trunc, _ = env.step(action[0].cpu().numpy())
            total += r
            next_obs = torch.tensor(obs, device=device)[None]
            h, z, _, _, _, _ = model.step(h, z, action, next_obs, sample=False)
            if term or trunc:
                break
        returns.append(total)
    env.close()
    return returns
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import numpy as np
import torch
from common import args_for, start_log, save_metrics, check_loss
from common import collect_pendulum, split_trajectories
from common import (
    RSSM,
    train_rssm,
    rssm_rollout_error,
    latent_cem,
    score_rssm_controller,
)


def main():
    args = args_for("Latent CEM planning with RSSM")
    device = torch.device(args.device)
    model = RSSM().to(device)
    if args.smoke:
        obs = torch.randn(4, 7, 3)
        act = torch.randn(4, 6, 1)
        r = torch.randn(4, 6)
        check_loss(model.loss(obs, act, r)[0], model)
        h, z = model.initial(obs[:1, 0])
        action = latent_cem(model, h, z, horizon=3, candidates=8)
        assert action.shape == (1, 1) and action.abs().max() <= 2
        return
    train, val, test = split_trajectories(collect_pendulum(args.episodes, args.seed))
    log = start_log(53, args)
    best = train_rssm(model, train, val, args, log)
    errors = rssm_rollout_error(model, test, device, horizon=15)
    returns = score_rssm_controller(model, device, range(2000, 2003), args.horizon)
    metrics = {
        "best_val_loss": best,
        "test_open_loop_h15": errors[-1],
        "test_return_mean": float(np.mean(returns)),
        "test_return_std": float(np.std(returns)),
        "returns": returns,
    }
    save_metrics(metrics)
    print(metrics)
    log.log(
        {
            "test/open_loop_h15": errors[-1],
            "test/return_mean": metrics["test_return_mean"],
        },
        step=args.epochs + 1,
    )
    log.finish()


if __name__ == "__main__":
    main()
```

## 53.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

默认最终控制评估只有 3 个独立初始种子，用于验证闭环完整性。研究比较应把评估种子增加到至少 10，并在同一硬件、同一候选数和同一时域下统计决策延迟。随机数据覆盖不足时，规划可能表现很差；结果仍可用来定位世界模型的问题。

## 53.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 53.7 对照实验：每次只改变一个因素

- **时域与误差：** 固定 RSSM 检查点，比较 5、15、30 步规划。需要在本章复制的 main 中跳过训练并加载本章权重，不能跨章使用检查点。报告规划耗时和真实回报。
- **均值与采样：** 在 `latent_cem` 的 `model.step` 中把 `sample=False` 改成 `True`，并对同一候选重复多粒子估值。只采样一次会显著增加打分噪声，不能把差结果归因于概率建模无效。
- **奖励头作用：** 对照重建 loss 下降而奖励 loss 停滞的检查点，查看控制性能。表征必须支持奖励判断，仅有可看的重建结果不够。

## 53.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 53.9 原始论文与官方资料

- [PlaNet 原论文](https://arxiv.org/abs/1811.04551)
- [PlaNet 作者项目](https://danijar.com/project/planet/)
- [PlaNet 官方代码](https://github.com/google-research/planet)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
