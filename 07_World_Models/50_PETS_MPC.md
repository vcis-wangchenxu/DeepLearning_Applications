# 第 50 章　PETS 与 MPC：让概率模型参与真实决策

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 50.1 本章要解决什么问题

本章把概率动力学接入模型预测控制：采样候选动作序列，在模型内展开多个粒子，使用 CEM 迭代保留高回报候选；真正进入环境的只有序列第一个动作。下一步收到新观测后重新规划。

教学实现保留 bootstrap 概率集成、粒子传播和 CEM 的主要流程。采用固定成员身份的轨迹采样近似 TS∞，并使用 Pendulum 已知奖励函数。它不包含原始 PETS 的全部优化、精英模型筛选及在线数据增量训练，也不声称复现其 MuJoCo 成绩。

## 50.2 先看数据与必要原理

### 规划优化的是动作序列，不是网络权重

\[
(a_t^*,\ldots,a_{t+H-1}^*)=\arg\max\mathbb E\sum_{k=0}^{H-1}\gamma^kr(\hat s_{t+k},a_{t+k}).
\]

CEM 从高斯采样动作序列，保留前若干名并重新估计均值/标准差。动作裁剪到 [-2,2]。一条候选序列复制成多个粒子，每个粒子固定选择一个集成成员，同时每步采样该成员的条件噪声。这样不会在每一步都任意切换动力学身份。

控制循环的关键是“只执行第一个动作”。如果一次把整条最优序列开环执行，模型误差会持续积累。滚动重规划利用新观测纠正预测误差，但无法根除模型在未覆盖区域的错误乐观。时域变长也不是必然更好，它同时增加可见未来与模型偏差。

## 50.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch50
cd /root/CxW/dl_ch50
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 50.4 完整代码：按顺序保存文件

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


class Dynamics(nn.Module):
    def __init__(self, state_mean, state_std, delta_mean, delta_std, probabilistic):
        super().__init__()
        self.net = mlp(4, 6 if probabilistic else 3)
        self.probabilistic = probabilistic
        for name, value in [
            ("state_mean", state_mean),
            ("state_std", state_std),
            ("delta_mean", delta_mean),
            ("delta_std", delta_std),
        ]:
            self.register_buffer(name, value.clone())

    def distribution(self, state, action):
        out = self.net(
            torch.cat([(state - self.state_mean) / self.state_std, action / 2], -1)
        )
        mean = out[..., :3]
        logvar = (
            out[..., 3:].clamp(-8, 2) if self.probabilistic else torch.zeros_like(mean)
        )
        return mean, logvar

    def loss(self, state, action, nxt):
        target = (nxt - state - self.delta_mean) / self.delta_std
        mean, logvar = self.distribution(state, action)
        if not self.probabilistic:
            return (mean - target).square().mean()
        return (
            0.5
            * (
                (mean - target).square() * (-logvar).exp() + logvar + np.log(2 * np.pi)
            ).mean()
        )

    def predict(self, state, action):
        mean, logvar = self.distribution(state, action)
        nxt = state + self.delta_mean + self.delta_std * mean
        variance = self.delta_std.square() * logvar.exp()
        return nxt, variance


def make_ensemble(data, device, count=1, probabilistic=False):
    s, a, ns, r = data
    delta = ns - s
    stats = (
        s.mean(0),
        s.std(0).clamp_min(1e-4),
        delta.mean(0),
        delta.std(0).clamp_min(1e-4),
    )
    return nn.ModuleList(
        [Dynamics(*stats, probabilistic).to(device) for _ in range(count)]
    )


def train_ensemble(models, train, val, args, log):
    optimizer = torch.optim.Adam(models.parameters(), lr=1e-3)
    bags = [
        torch.randint(len(train[0]), (len(train[0]),), device=args.device)
        for _ in models
    ]
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        models.train()
        losses = []
        for _ in range(40):
            loss = 0.0
            for model, bag in zip(models, bags):
                idx = bag[torch.randint(len(bag), (256,), device=args.device)]
                loss = loss + model.loss(train[0][idx], train[1][idx], train[2][idx])
            loss = loss / len(models)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(models.parameters(), 10.0)
            optimizer.step()
            losses.append(loss.item())
        models.eval()
        with torch.no_grad():
            score = float(
                torch.stack([m.loss(val[0], val[1], val[2]) for m in models]).mean()
            )
        log.log(
            {"train/dynamics_loss": float(np.mean(losses)), "val/dynamics_loss": score},
            step=epoch,
        )
        if score < best:
            best = score
            torch.save(models.state_dict(), "best_world.pth")
    models.load_state_dict(
        torch.load("best_world.pth", map_location=args.device, weights_only=True)
    )
    return best


@torch.no_grad()
def one_step_metrics(models, data):
    s, a, ns, _ = data
    values = [m.predict(s, a) for m in models]
    means = torch.stack([x[0] for x in values])
    variances = torch.stack([x[1] for x in values])
    mean = means.mean(0)
    total_var = variances.mean(0) + means.var(0, unbiased=False)
    metrics = {
        "mse": float((mean - ns).square().mean()),
        "persistence_mse": float((s - ns).square().mean()),
        "epistemic_variance": float(means.var(0, unbiased=False).mean()),
    }
    if models[0].probabilistic:
        logp = -0.5 * (
            (ns[None] - means).square() / variances
            + variances.log()
            + np.log(2 * np.pi)
        ).sum(-1)
        metrics["mixture_nll"] = float(
            -(torch.logsumexp(logp, 0) - np.log(len(models))).mean()
        )
        half_width = 1.645 * total_var.sqrt()
        metrics["moment_gaussian_90_coverage"] = float(
            ((ns - mean).abs() <= half_width).float().mean()
        )
        metrics["aleatoric_variance"] = float(variances.mean())
    return metrics


@torch.no_grad()
def rollout_error(models, trajectories, device, horizon):
    truths, actions = [], []
    for obs, act, rew in trajectories:
        for start in range(0, len(act) - horizon + 1, 20):
            truths.append(obs[start : start + horizon + 1])
            actions.append(act[start : start + horizon])
    truth = torch.tensor(np.asarray(truths), device=device)
    actions = torch.tensor(np.asarray(actions), device=device)
    state = truth[:, 0]
    for t in range(horizon):
        state = torch.stack([m.predict(state, actions[:, t])[0] for m in models]).mean(
            0
        )
    return float((state - truth[:, -1]).square().mean())


def pendulum_reward(state, action):
    angle = torch.atan2(state[:, 1], state[:, 0])
    return -(
        angle.square() + 0.1 * state[:, 2].square() + 0.001 * action[:, 0].square()
    )


@torch.no_grad()
def cem_action(models, state, horizon=15, candidates=64, particles=5, iterations=3):
    device = state.device
    mean = torch.zeros(horizon, 1, device=device)
    std = torch.full_like(mean, 1.5)
    members = torch.randint(len(models), (candidates * particles,), device=device)
    row = torch.arange(candidates * particles, device=device)
    for _ in range(iterations):
        plans = (mean + std * torch.randn(candidates, horizon, 1, device=device)).clamp(
            -2, 2
        )
        predicted = state[None].expand(candidates * particles, -1).clone()
        score = torch.zeros(candidates * particles, device=device)
        for t in range(horizon):
            action = plans[:, t].repeat_interleave(particles, 0)
            score += (0.99**t) * pendulum_reward(predicted, action)
            outputs = [m.predict(predicted, action) for m in models]
            mu = torch.stack([v[0] for v in outputs])[members, row]
            var = torch.stack([v[1] for v in outputs])[members, row]
            predicted = (
                mu + var.sqrt() * torch.randn_like(mu)
                if models[0].probabilistic
                else mu
            )
        scores = score.reshape(candidates, particles).mean(1)
        elite = plans[scores.topk(max(4, candidates // 8)).indices]
        mean = elite.mean(0)
        std = elite.std(0).clamp_min(0.05)
    return mean[0]


@torch.no_grad()
def evaluate_mpc(models, device, horizon, seeds=range(2000, 2003)):
    env = make_env("Pendulum-v1", 0)
    returns = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total = 0.0
        while True:
            action = cem_action(models, torch.tensor(obs, device=device), horizon)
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
import numpy as np
import torch
from common import args_for, start_log, save_metrics, check_loss
from common import collect_pendulum, split_trajectories, flatten_transitions
from common import make_ensemble, train_ensemble, one_step_metrics, rollout_error
from common import evaluate_mpc, cem_action


def main():
    args = args_for("PETS 与 MPC：让概率模型参与真实决策")
    device = torch.device(args.device)
    if args.smoke:
        s = torch.randn(32, 3)
        a = torch.randn(32, 1).clamp(-2, 2)
        data = [s, a, s + 0.1 * torch.randn_like(s), torch.randn(32)]
        models = make_ensemble(data, device, count=5, probabilistic=True)
        loss = sum(m.loss(*data[:3]) for m in models) / len(models)
        check_loss(loss, models)
        action = cem_action(
            models, s[0], horizon=3, candidates=8, particles=2, iterations=1
        )
        assert action.shape == (1,) and action.abs().max() <= 2
        return
    trajectories = collect_pendulum(args.episodes, args.seed)
    train_traj, val_traj, test_traj = split_trajectories(trajectories)
    train = flatten_transitions(train_traj, device)
    val = flatten_transitions(val_traj, device)
    test = flatten_transitions(test_traj, device)
    models = make_ensemble(train, device, count=5, probabilistic=True)
    log = start_log(50, args)
    best = train_ensemble(models, train, val, args, log)
    metrics = one_step_metrics(models, test)
    for horizon in (1, 5, 15):
        metrics[f"rollout_mse_h{horizon}"] = rollout_error(
            models, test_traj, device, horizon
        )
    returns = evaluate_mpc(models, device, args.horizon)
    metrics["control_return_mean"] = float(np.mean(returns))
    metrics["control_return_std"] = float(np.std(returns))
    metrics["control_returns"] = returns
    metrics["best_val_loss"] = best
    save_metrics(metrics)
    print(metrics)
    log.log(
        {"test/" + k: v for k, v in metrics.items() if isinstance(v, (int, float))},
        step=args.epochs + 1,
    )
    log.finish()


if __name__ == "__main__":
    main()
```

## 50.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

默认收集 60 条完整轨迹，按 70%/15%/15% 分为训练、验证、测试。每条 Pendulum 轨迹的最长长度由环境 TimeLimit 决定。所有统计量和 bootstrap 袋只接触训练部分；验证损失选最佳模型，测试只用于最终报告。`persistence_mse` 是预测下一状态等于当前状态的基线，必须纳入比较。

## 50.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 50.7 对照实验：每次只改变一个因素

- **规划时域：** 分别运行 `--horizon 5`、`15`、`30`。同一检查点下比较真实回报和每次决策耗时，不能只比较模型内预测收益。
- **粒子传播：** 将 particles=5 改为 1 或 20。候选数不变时，更多粒子降低回报估计噪声但增加计算量。
- **模型误差与收益：** 使用训练早期和最佳验证模型规划。若验证误差更低却真实回报更差，检查规划访问的状态分布、奖励敏感方向和时域，而不是直接否定监督损失。

## 50.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 50.9 原始论文与官方资料

- [PETS 原论文](https://arxiv.org/abs/1805.12114)
- [PETS 官方代码](https://github.com/kchua/handful-of-trials)
- [Pendulum 奖励定义](https://gymnasium.farama.org/environments/classic_control/pendulum/)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
