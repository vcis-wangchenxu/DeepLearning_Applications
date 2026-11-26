# 第 60 章　综合研究项目：世界模型对照实验与可信结果报告

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 60.1 本章要解决什么问题

本章把课程中的数据、建模、规划和评估组合成一套能实际运行的研究项目。问题是：在相同 Pendulum 随机轨迹预算下，确定性单模型与概率集成，谁能更好地支持闭环 MPC？除了测试预测误差，还比较真实回报、持久性基线、规划时域验证和随机控制基线。

代码一次训练两种方法，使用同一份轨迹和相同数据划分；在控制验证种子上选择规划时域，再用全新种子最终测试。运行三个独立训练种子后，内置 aggregate 模式生成汇总 CSV 和成对 bootstrap 区间。它是一个完整的小型研究流程，不把结论预设成“概率模型必定更好”。

## 60.2 先看数据与必要原理

### 先写可检验假设，再看结果

主比较只有一个关键差别：`deterministic` 为一个标准化 MSE 动力学网络；`probabilistic` 为三个高斯 bootstrap 成员。网络宽度、数据量、优化器、验证规则和最终环境初值保持可比较。概率集成参数量与训练计算量更大，因此不能把结果称为同参数预算比较。

预先固定三类集合：训练轨迹用于更新参数；留出轨迹验证损失选择模型；控制验证种子选择规划时域。最后测试包括未见轨迹上的预测和未见初始条件上的真实回报。最终测试不参与修改模型或挑选 H。

每个训练种子输出一个 paired difference：该种子的概率方法平均测试回报减去确定性方法平均回报。多个种子的成对差再做 bootstrap，避免把同一个模型的 10 条测试 episode 当成 10 次独立训练。三个训练种子的区间仍很粗，适合方法学练习；正式结论应增加种子与任务。

除统计显著性还要问效应大小：如果收益只有几分，但决策时间变成三倍，实际应用可能不值得。这里默认不计时，以免把数据传输与模型内规划混在一起；你可以围绕同设备、预热和同步后的完整决策函数增加计时实验。

## 60.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch60
cd /root/CxW/dl_ch60
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 60.4 完整代码：按顺序保存文件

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
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import args_for, start_log, save_metrics, check_loss, make_env
from common import collect_pendulum, split_trajectories, flatten_transitions
from common import (
    make_ensemble,
    one_step_metrics,
    rollout_error,
    evaluate_mpc,
    cem_action,
)


def bootstrap(values, seed=2026, repeats=5000):
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, (repeats, len(values)), replace=True).mean(1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def aggregate():
    paths = sorted(Path(".").glob("results_seed_*.json"))
    rows = [json.loads(p.read_text()) for p in paths]
    assert len(rows) >= 3, "first run at least three independent training seeds"
    seeds = [r["seed"] for r in rows]
    assert len(set(seeds)) == len(seeds)
    budgets = {(r["episodes"], r["epochs"]) for r in rows}
    assert len(budgets) == 1, "compare identical data and training budgets"
    table = []
    for name in ["random", "deterministic", "probabilistic"]:
        values = np.array([r["methods"][name]["return_mean"] for r in rows])
        table.append(
            {
                "method": name,
                "training_seeds": len(rows),
                "mean_return": float(values.mean()),
                "std_across_training_seeds": float(values.std(ddof=1)),
            }
        )
    differences = [
        r["methods"]["probabilistic"]["return_mean"]
        - r["methods"]["deterministic"]["return_mean"]
        for r in rows
    ]
    summary = {
        "per_method": table,
        "paired_difference_mean": float(np.mean(differences)),
        "paired_bootstrap_95_interval": bootstrap(differences),
        "training_seeds": seeds,
    }
    with open("summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    Path("summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def random_score(seeds):
    env = make_env("Pendulum-v1", 0)
    scores = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        env.action_space.seed(seed)
        total = 0.0
        while True:
            obs, r, term, trunc, _ = env.step(env.action_space.sample())
            total += r
            if term or trunc:
                break
        scores.append(total)
    env.close()
    return scores


def main():
    args = args_for("Research comparison: deterministic vs probabilistic MPC")
    if args.variant == "aggregate":
        aggregate()
        return
    device = torch.device(args.device)
    if args.smoke:
        s = torch.randn(16, 3)
        a = torch.randn(16, 1)
        ns = s + 0.1 * torch.randn_like(s)
        data = [s, a, ns, torch.randn(16)]
        models = make_ensemble(data, device, count=3, probabilistic=True)
        check_loss(sum(m.loss(s, a, ns) for m in models), models)
        interval = bootstrap([1, 2, 3], repeats=100)
        assert len(interval) == 2 and interval[0] <= interval[1]
        action = cem_action(models, s[0], 3, 8, 2, 1)
        assert torch.isfinite(action).all()
        return
    rows = collect_pendulum(args.episodes, args.seed)
    train_rows, val_rows, test_rows = split_trajectories(rows)
    train = flatten_transitions(train_rows, device)
    val = flatten_transitions(val_rows, device)
    test = flatten_transitions(test_rows, device)
    methods = {
        "deterministic": make_ensemble(train, device, 1, False),
        "probabilistic": make_ensemble(train, device, 3, True),
    }
    optimizers = {
        name: torch.optim.Adam(model.parameters(), lr=1e-3)
        for name, model in methods.items()
    }
    bags = {
        name: [
            torch.randint(len(train[0]), (len(train[0]),), device=device) for _ in model
        ]
        for name, model in methods.items()
    }
    best = {name: float("inf") for name in methods}
    log = start_log(60, args)
    for epoch in range(1, args.epochs + 1):
        metrics = {}
        for name, models in methods.items():
            models.train()
            losses = []
            for _ in range(40):
                loss = 0.0
                for model, bag in zip(models, bags[name]):
                    idx = bag[torch.randint(len(bag), (256,), device=device)]
                    loss = loss + model.loss(
                        train[0][idx], train[1][idx], train[2][idx]
                    )
                loss = loss / len(models)
                optimizers[name].zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(models.parameters(), 10.0)
                optimizers[name].step()
                losses.append(loss.item())
            models.eval()
            with torch.no_grad():
                v = float(torch.stack([m.loss(*val[:3]) for m in models]).mean())
            metrics[name + "/train_loss"] = float(np.mean(losses))
            metrics[name + "/val_loss"] = v
            if v < best[name]:
                best[name] = v
                torch.save(models.state_dict(), f"{name}_seed{args.seed}.pth")
        log.log(metrics, step=epoch)
    validation_seeds = range(1000, 1003)
    test_seeds = range(2000, 2010)
    results = {}
    for name, models in methods.items():
        models.load_state_dict(
            torch.load(
                f"{name}_seed{args.seed}.pth", map_location=device, weights_only=True
            )
        )
        validation_scores = {}
        for horizon in sorted(set([5, args.horizon])):
            scores = evaluate_mpc(models, device, horizon, validation_seeds)
            validation_scores[horizon] = float(np.mean(scores))
        selected = max(validation_scores, key=validation_scores.get)
        scores = evaluate_mpc(models, device, selected, test_seeds)
        metrics = one_step_metrics(models, test)
        metrics["rollout_h15_mse"] = rollout_error(models, test_rows, device, 15)
        metrics["selected_horizon"] = selected
        metrics["validation_returns"] = validation_scores
        metrics["return_mean"] = float(np.mean(scores))
        metrics["returns"] = scores
        metrics["parameters"] = sum(p.numel() for p in models.parameters())
        results[name] = metrics
    scores = random_score(test_seeds)
    results["random"] = {"return_mean": float(np.mean(scores)), "returns": scores}
    output = {
        "seed": args.seed,
        "episodes": args.episodes,
        "epochs": args.epochs,
        "collected_transitions": sum(len(row[1]) for row in rows),
        "validation_seeds": list(validation_seeds),
        "test_seeds": list(test_seeds),
        "candidate_horizons": sorted(set([5, args.horizon])),
        "methods": results,
    }
    Path(f"results_seed_{args.seed}.json").write_text(json.dumps(output, indent=2))
    save_metrics(output)
    print(json.dumps(output, indent=2))
    log.log(
        {
            name + "/test_return": metrics["return_mean"]
            for name, metrics in results.items()
        },
        step=args.epochs + 1,
    )
    log.finish()


if __name__ == "__main__":
    main()
```

## 60.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

完整运行顺序：

```bash
python main.py --seed 7 --episodes 60 --epochs 60
python main.py --seed 42 --episodes 60 --epochs 60
python main.py --seed 2026 --episodes 60 --epochs 60
python main.py --variant aggregate
```

每次都生成带 seed 的权重和 JSON，三次运行后生成 `summary.csv` 与 `summary.json`。聚合阶段没有训练，因此不创建新的 SwanLab 实验。真实控制规划较耗时，可先用 `--episodes 20 --epochs 5 --horizon 5` 验证流程；这些快速设置的结果不能与完整预算混合聚合。

报告结构建议依次写：研究问题；预先确定的比较项；环境/数据/预算；模型差异；选模规则；每种子的原始结果；汇总区间；失败案例；计算成本；方法适用范围。课程里的代码是研究起点，论文级结论还需要更广的任务和充分的独立重复。

## 60.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 60.7 对照实验：每次只改变一个因素

- **完整主比较：** 按运行区依次使用 7、42、2026 三个种子，再运行 aggregate。检查输出是否包含所有三次训练，而不是重复同一个 JSON 文件。
- **额外容量控制：** 把确定性模型也变为三成员确定性集成，以区分“集成效应”和“概率输出效应”。这会改变方法定义，应使用新的实验目录，不能混进原来的聚合结果。
- **数据预算：** 分别设置 `--episodes 20`、`60`、`120`，其他条件一致。每个预算单独聚合，绘制真实交互数据量与测试回报，而不是只画训练 epoch。
- **失败案例分析：** 从差回报 episode 里记录每一步真实状态、模型预测和动作，定位误差来自哪些区域。若模型利用错误奖励高估，把原因写成可复查证据，不用“随机种子不好”结束分析。

## 60.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 60.9 原始论文与官方资料

- [PETS 原论文](https://arxiv.org/abs/1805.12114)
- [Deep RL that Matters：实验设计](https://arxiv.org/abs/1709.06560)
- [Deep RL at the Edge of the Statistical Precipice](https://arxiv.org/abs/2108.13264)
- [rliable 作者实现](https://github.com/google-research/rliable)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
