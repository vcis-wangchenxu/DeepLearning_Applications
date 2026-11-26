# 第 56 章　TD-MPC 与 TD-MPC2：面向决策学习潜动力学

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 56.1 本章要解决什么问题

本章使用不重建观测的潜模型：编码器、潜动力学、奖励预测、双 Q 和动作先验共同训练，规划末端用 Q 值补足有限时域。你将比较“把世界看得像”与“保留对决策重要的信息”两类学习目标。

主代码是 Pendulum 上的 TD-MPC 核心机制实验，使用固定随机轨迹数据和简化 CEM。它没有完整在线数据迭代、原始 MPPI 实现、多任务任务嵌入，也未实现 TD-MPC2 全部 SimNorm、分布式价值与尺度处理。因此它不是 TD-MPC2 的逐项复现；版本差异通过官方资料和本章消融来理解。

## 56.2 先看数据与必要原理

### 为什么要预测奖励与终端价值

潜状态 z 没有像素重建目标。训练包含：潜状态一致性、奖励回归、TD 价值回归。若只做一致性且编码器可任意学习，常数表示也可能降低损失，因此必须关注奖励和价值是否保留任务信息。

\[
L=\sum_{k=0}^{H-1}\rho^k[\|d(z_k,a_k)-\operatorname{sg}(h_{target}(o_{k+1}))\|^2
+\|\hat r_k-r_k\|^2+c\|Q(z_k,a_k)-y_k\|^2].
\]

规划评分为模型预测的 H 步奖励加 \(\gamma^H Q(z_H,\pi(z_H))\)。没有终端价值时，短时域可能看不到摆起后的长期收益；有错误的 Q 时，规划器也可能被虚高尾值引导。

| 主题 | 本节代码 | TD-MPC2 中需进一步学习的部分 |
|---|---|---|
| 表征 | Tanh 潜向量与目标编码器 | 结构化归一化与规模稳定性 |
| 价值 | 两个标量 Q | 更鲁棒的价值学习与集成设计 |
| 任务 | 单一 Pendulum | 多任务条件化与广泛任务分布 |
| 数据 | 固定随机轨迹 | 在线控制与持续更新 |

这些差异影响方法能力和实验结论，不只是实现速度。

## 56.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch56
cd /root/CxW/dl_ch56
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 56.4 完整代码：按顺序保存文件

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


class LatentControl(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(mlp(3, 32, 64), nn.Tanh())
        self.dynamics = nn.Sequential(mlp(33, 32, 64), nn.Tanh())
        self.reward = mlp(33, 1, 64)
        self.q1 = mlp(33, 1, 64)
        self.q2 = mlp(33, 1, 64)
        self.actor = nn.Sequential(mlp(32, 1, 64), nn.Tanh())

    def action(self, z):
        return 2 * self.actor(z)

    def q(self, z, a):
        x = torch.cat([z, a / 2], -1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def step(self, z, a):
        x = torch.cat([z, a / 2], -1)
        return self.dynamics(x), self.reward(x).squeeze(-1)


def latent_loss(model, target, obs, actions, rewards):
    z = model.encoder(obs[:, 0])
    loss = 0.0
    for t in range(actions.size(1)):
        predicted, rhat = model.step(z, actions[:, t])
        q1, q2 = model.q(z, actions[:, t])
        with torch.no_grad():
            znext = target.encoder(obs[:, t + 1])
            a = target.action(znext)
            tq1, tq2 = target.q(znext, a)
            y = rewards[:, t] / 10 + 0.99 * torch.minimum(tq1, tq2)
        consistency = F.mse_loss(predicted, znext)
        reward_loss = F.mse_loss(rhat, rewards[:, t] / 10)
        value_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        loss = loss + (0.8**t) * (consistency + reward_loss + 0.1 * value_loss)
        z = predicted
    return loss / actions.size(1)


@torch.no_grad()
def latent_plan(model, obs, horizon=5, candidates=64):
    z0 = model.encoder(obs[None])
    mean = torch.zeros(horizon, 1, device=obs.device)
    std = torch.ones_like(mean) * 1.5
    for _ in range(3):
        plans = (
            mean + std * torch.randn(candidates, horizon, 1, device=obs.device)
        ).clamp(-2, 2)
        z = z0.expand(candidates, -1).clone()
        scores = torch.zeros(candidates, device=obs.device)
        for t in range(horizon):
            if t == 0:
                plans[:8, t] = model.action(z[:8])
            z, r = model.step(z, plans[:, t])
            scores += (0.99**t) * r
        q1, q2 = model.q(z, model.action(z))
        scores += (0.99**horizon) * torch.minimum(q1, q2)
        elite = plans[scores.topk(8).indices]
        mean = elite.mean(0)
        std = elite.std(0).clamp_min(0.05)
    return mean[0]


@torch.no_grad()
def eval_latent(model, device, horizon, seeds):
    env = make_env("Pendulum-v1", 0)
    returns = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total = 0.0
        while True:
            action = latent_plan(model, torch.tensor(obs, device=device), horizon)
            obs, r, term, trunc, _ = env.step(action.cpu().numpy())
            total += r
            if term or trunc:
                break
        returns.append(total)
    env.close()
    return returns
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import copy
import numpy as np
import torch
from torch import nn
from common import args_for, start_log, save_metrics, check_loss
from common import collect_pendulum, split_trajectories, sequence_batch
from common import LatentControl, latent_loss, latent_plan, eval_latent


def main():
    args = args_for("Task-oriented latent dynamics and terminal Q")
    device = torch.device(args.device)
    model = LatentControl().to(device)
    target = copy.deepcopy(model).requires_grad_(False)
    if args.smoke:
        o = torch.randn(4, 6, 3)
        a = torch.randn(4, 5, 1)
        r = torch.randn(4, 5)
        check_loss(latent_loss(model, target, o, a, r), model)
        action = latent_plan(model, o[0, 0], horizon=3)
        assert action.shape == (1,) and action.abs().max() <= 2
        return
    train, val, test = split_trajectories(collect_pendulum(args.episodes, args.seed))
    body = [p for name, p in model.named_parameters() if not name.startswith("actor.")]
    optimizer = torch.optim.Adam(body, lr=5e-4)
    actor_optimizer = torch.optim.Adam(model.actor.parameters(), lr=3e-4)
    log = start_log(56, args)
    best = float("inf")
    validation = sequence_batch(val, 64, 5, device)
    for epoch in range(1, args.epochs + 1):
        for _ in range(40):
            batch = sequence_batch(train, 32, 5, device)
            loss = latent_loss(model, target, *batch)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(body, 10.0)
            optimizer.step()
            z = model.encoder(batch[0][:, 0]).detach()
            for p in body:
                p.requires_grad_(False)
            q1, q2 = model.q(z, model.action(z))
            actor_loss = -torch.minimum(q1, q2).mean()
            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()
            for p in body:
                p.requires_grad_(True)
            with torch.no_grad():
                for p, q in zip(model.parameters(), target.parameters()):
                    q.lerp_(p, 0.01)
        with torch.no_grad():
            v = latent_loss(model, target, *validation).item()
        log.log(
            {
                "train/model_loss": loss.item(),
                "train/actor_loss": actor_loss.item(),
                "val/model_loss": v,
            },
            step=epoch,
        )
        if v < best:
            best = v
            torch.save(model.state_dict(), "best.pth")
    model.load_state_dict(
        torch.load("best.pth", map_location=device, weights_only=True)
    )
    model.eval()
    scores = eval_latent(model, device, args.horizon, range(2000, 2003))
    metrics = {
        "test_return_mean": float(np.mean(scores)),
        "returns": scores,
        "selected_val_loss": best,
    }
    save_metrics(metrics)
    print(metrics)
    log.log({"test/return_mean": metrics["test_return_mean"]}, step=args.epochs + 1)
    log.finish()


if __name__ == "__main__":
    main()
```

## 56.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

本章价值损失使用不断更新的目标网络，验证 loss 的尺度可能随价值目标变化。因此选取最小验证 loss 只是固定教学选模规则，不保证最佳控制性能；研究实验应预先定义控制验证集与完整选模预算。

## 56.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 56.7 对照实验：每次只改变一个因素

- **尾值消融：** 在 latent_plan 中去掉最后的 Q 加项，固定其他条件，比较短时域 5 与较长时域 15。尾值价值依赖 Q 估计准确性。
- **表示一致性权重：** 把 consistency 系数从 1 改为 0 或 10。只关心预测表示可能忽略回报，完全去掉一致性可能使多步潜滚动漂移。
- **固定数据与在线更新：** 收集当前规划器的真实轨迹后重新训练模型，单独记录新增交互量。不要把拥有额外策略数据的模型与纯离线版本按“相同训练 epoch”比较。

## 56.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 56.9 原始论文与官方资料

- [TD-MPC 原论文](https://arxiv.org/abs/2203.04955)
- [TD-MPC 作者实现](https://github.com/nicklashansen/tdmpc)
- [TD-MPC2 作者项目](https://www.tdmpc2.com/)
- [TD-MPC2 官方代码](https://github.com/nicklashansen/tdmpc2)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
