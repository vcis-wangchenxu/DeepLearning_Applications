# 第 49 章　概率动力学：预测分布、模型集成与不确定性

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 49.1 本章要解决什么问题

主实验把确定性动力学换成对角高斯条件分布，并训练五个 bootstrap 成员。你会同时看到下一状态均值、成员内部方差、成员均值分歧，以及真实转移落在预测区间内的比例。

这里实现概率回归与集成的不确定性诊断，不把“网络输出了方差”当成可靠不确定性的保证。Pendulum 本身的动力学近似确定，但有限数据、未建模因素和函数近似仍会影响预测分布；本节正适合检查这种区分。

## 49.2 先看数据与必要原理

### 两类方差与 NLL

网络输出均值和 log-variance。对标准化增量 y：

\[
L=\frac12[(y-\mu)^2\exp(-\ell)+\ell+\log(2\pi)],\quad \ell=\log\sigma^2.
\]

输出方差的上、下界用于防止数值退化。最小化 NLL 同时惩罚预测偏差和无节制放大方差。五个成员使用不同初始化、固定 bootstrap 训练袋；不能复制同一个网络五次后称其为五个独立模型。

总方差按全概率方差分解：\(E[\sigma_i^2]+Var[\mu_i]\)。第一项常用作条件噪声近似，第二项常用作模型分歧近似；它们不是经过证明的现实风险上界。代码另外计算等权高斯混合的精确 log-density。90% 区间使用矩匹配高斯近似，所以不会强制覆盖率恰好 90%，也不等于高斯混合的精确分位区间。

## 49.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch49
cd /root/CxW/dl_ch49
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 49.4 完整代码：按顺序保存文件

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
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import numpy as np
import torch
from common import args_for, start_log, save_metrics, check_loss
from common import collect_pendulum, split_trajectories, flatten_transitions
from common import make_ensemble, train_ensemble, one_step_metrics, rollout_error


def main():
    args = args_for("概率动力学：预测分布、模型集成与不确定性")
    device = torch.device(args.device)
    if args.smoke:
        s = torch.randn(32, 3)
        a = torch.randn(32, 1).clamp(-2, 2)
        data = [s, a, s + 0.1 * torch.randn_like(s), torch.randn(32)]
        models = make_ensemble(data, device, count=5, probabilistic=True)
        loss = sum(m.loss(*data[:3]) for m in models) / len(models)
        check_loss(loss, models)
        return
    trajectories = collect_pendulum(args.episodes, args.seed)
    train_traj, val_traj, test_traj = split_trajectories(trajectories)
    train = flatten_transitions(train_traj, device)
    val = flatten_transitions(val_traj, device)
    test = flatten_transitions(test_traj, device)
    models = make_ensemble(train, device, count=5, probabilistic=True)
    log = start_log(49, args)
    best = train_ensemble(models, train, val, args, log)
    metrics = one_step_metrics(models, test)
    for horizon in (1, 5, 15):
        metrics[f"rollout_mse_h{horizon}"] = rollout_error(
            models, test_traj, device, horizon
        )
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

## 49.5 运行与逐步检查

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

## 49.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 49.7 对照实验：每次只改变一个因素

- **成员数：** 将 `count=5` 改为 1、3、7，记录成员分歧、测试 NLL、训练时间。单模型的 ensemble epistemic variance 为零，不能据此断言模型没有认知不确定性。
- **方差边界：** 调整 logvar 截断范围，查看覆盖率与 NLL。区间很宽会提高覆盖率，却降低实用性，应同时看区间宽度。
- **bootstrap：** 将每个成员 bag 改成相同索引，仅保留不同初始化；比较分歧变化。bootstrap 与初始化都是形成多样性的来源，但都不保证校准。

## 49.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 49.9 原始论文与官方资料

- [PETS：概率集成动力学原论文](https://arxiv.org/abs/1805.12114)
- [Deep Ensembles 原论文](https://arxiv.org/abs/1612.01474)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
