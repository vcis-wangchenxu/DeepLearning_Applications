# 第 54 章　Dreamer V1 / V2 / V3：通过想象训练策略

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 54.1 本章要解决什么问题

本章把每一步在线 CEM 搜索换成可直接输出动作的 Actor。先训练 RSSM，再冻结世界模型，在潜空间里生成可微分想象轨迹，训练 Actor 和 Critic，最后把 Actor 接回真实 Pendulum。

主代码是连续潜变量、连续动作的 Dreamer V1 风格核心实验，使用固定离线随机轨迹训练世界模型；它没有 Dreamer 完整在线交互—更新循环，因此不能称作完整 Dreamer 复现。V2/V3 的改动会做明确对照，避免把同一份连续高斯代码贴上不同版本名字。

## 54.2 先看数据与必要原理

### 三代算法放在同一个位置理解

| 部分 | V1 代表性设计 | V2 的关键变化 | V3 的关键变化 |
|---|---|---|---|
| 潜变量 | 连续随机潜变量 | 离散分类潜变量与直通估计 | 离散潜变量，进一步稳定训练 |
| 策略训练 | 潜空间想象与价值梯度 | 支持 Atari 等离散行为学习 | 跨任务尺度与优化鲁棒性增强 |
| 学习稳定性 | 重建、奖励、KL、λ-return | KL balancing 等 | symlog、分桶分布目标、归一化等组合 |

本代码只实现第一列的核心训练路径。完整 V3 不是“把 MSE 换成 symlog”这么简单，不能用单个技巧代替整套算法。

想象得到 \((z_t,h_t,a_t,\hat r_t)\)，使用 λ-return：

\[
G_t^\lambda=\hat r_t+\gamma[(1-\lambda)V_{target}(s_{t+1})+\lambda G_{t+1}^\lambda].
\]

Actor 最大化想象 return，并保留从未来奖励经过动力学到动作的梯度。Critic 回归停止梯度后的 return。世界模型参数被冻结，但它的运算仍需参与 autograd；在想象循环外包 `no_grad()` 会让 Actor 失去学习信号。初始化潜状态来自训练轨迹中的后验，而非任意高斯噪声。

## 54.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch54
cd /root/CxW/dl_ch54
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 54.4 完整代码：按顺序保存文件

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
import copy
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from common import args_for, mlp, start_log, save_metrics, check_loss
from common import collect_pendulum, split_trajectories, sequence_batch
from common import RSSM, train_rssm, score_rssm_controller


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(72, 2)

    def forward(self, feature, deterministic=False):
        mean, logstd = self.net(feature).chunk(2, -1)
        dist = Normal(mean, logstd.clamp(-5, 1).exp())
        u = mean if deterministic else dist.rsample()
        action = 2 * u.tanh()
        logp = (dist.log_prob(u) - torch.log(2 * (1 - u.tanh().square()) + 1e-6)).sum(
            -1
        )
        return action, logp


def imagined_returns(model, actor, target_value, h, z, horizon):
    features = []
    rewards = []
    next_values = []
    entropies = []
    for _ in range(horizon):
        feature = torch.cat([h, z], -1)
        features.append(feature)
        action, logp = actor(feature)
        h, z, _, _, _, reward = model.step(h, z, action, sample=True)
        rewards.append(reward)
        entropies.append(-logp)
        next_values.append(target_value(torch.cat([h, z], -1)).squeeze(-1))
    target = next_values[-1]
    returns = []
    for t in reversed(range(horizon)):
        target = rewards[t] + 0.99 * (0.05 * next_values[t] + 0.95 * target)
        returns.append(target)
    return torch.stack(features), torch.stack(returns[::-1]), torch.stack(entropies)


@torch.no_grad()
def posterior_starts(model, trajectories, device):
    obs, actions, _ = sequence_batch(trajectories, 32, 10, device)
    h, z = model.initial(obs[:, 0])
    for t in range(actions.size(1)):
        h, z, _, _, _, _ = model.step(h, z, actions[:, t], obs[:, t + 1], sample=False)
    return h, z


def main():
    args = args_for("Dreamer-style imagined actor critic")
    device = torch.device(args.device)
    model = RSSM().to(device)
    actor = Actor().to(device)
    value = mlp(72, 1).to(device)
    target_value = copy.deepcopy(value).requires_grad_(False)
    if args.smoke:
        model.requires_grad_(False)
        h, z = model.initial(torch.randn(4, 3))
        features, returns, entropy = imagined_returns(
            model, actor, target_value, h, z, 4
        )
        check_loss(-returns.mean() - 0.001 * entropy.mean(), actor)
        assert all(p.grad is None for p in model.parameters())
        return
    train, val, test = split_trajectories(collect_pendulum(args.episodes, args.seed))
    log = start_log(54, args)
    train_rssm(model, train, val, args, log)
    model.eval().requires_grad_(False)
    ao = torch.optim.Adam(actor.parameters(), lr=1e-4)
    vo = torch.optim.Adam(value.parameters(), lr=3e-4)
    best = -float("inf")
    for update in range(1, 501):
        h, z = posterior_starts(model, train, device)
        features, returns, entropy = imagined_returns(
            model, actor, target_value, h, z, args.horizon
        )
        actor_loss = -returns.mean() - 0.001 * entropy.mean()
        ao.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        ao.step()
        predicted = value(features.detach()).squeeze(-1)
        critic_loss = (predicted - returns.detach()).square().mean()
        vo.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(value.parameters(), 10.0)
        vo.step()
        with torch.no_grad():
            for p, q in zip(value.parameters(), target_value.parameters()):
                q.lerp_(p, 0.01)
        if update % 25 == 0:
            metrics = {
                "imagined/actor_loss": actor_loss.item(),
                "imagined/value_loss": critic_loss.item(),
                "imagined/return": float(returns.detach().mean()),
            }
            if update % 100 == 0:
                scores = score_rssm_controller(
                    model, device, range(1000, 1003), actor=lambda x: actor(x, True)
                )
                score = float(np.mean(scores))
                metrics["val/real_return"] = score
                if score > best:
                    best = score
                    torch.save(actor.state_dict(), "best_actor.pth")
            log.log(metrics, step=args.epochs + update)
    actor.load_state_dict(
        torch.load("best_actor.pth", map_location=device, weights_only=True)
    )
    scores = score_rssm_controller(
        model, device, range(2000, 2010), actor=lambda x: actor(x, True)
    )
    metrics = {
        "test_return_mean": float(np.mean(scores)),
        "test_returns": scores,
        "best_val_return": best,
    }
    save_metrics(metrics)
    print(metrics)
    torch.save(value.state_dict(), "value.pth")
    log.log({"test/return_mean": metrics["test_return_mean"]}, step=args.epochs + 501)
    log.finish()


if __name__ == "__main__":
    main()
```

## 54.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

最终控制仍需 RSSM 读取真实观测并更新隐状态，Actor 只替代 CEM 搜索。`value.pth` 是最后一次更新的 Critic，不与 best Actor 组成继续训练状态；本节交付用于最终推理和学习验证。

## 54.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 54.7 对照实验：每次只改变一个因素

- **想象时域：** 对照 `--horizon 5`、`15`、`30`。模型误差随时域扩散，Actor 还可能主动找到模型漏洞；真实验证回报优先于想象 return。
- **冻结模型是否切断梯度：** smoke 检查世界模型没有参数梯度，而 Actor 有有限梯度。尝试把想象置于 no_grad 中会导致训练失败，理解“固定参数”和“不构建计算图”的区别。
- **数据迭代：** 完成本章后，扩展为每 100 次 Actor 更新采集新策略轨迹、并入训练 replay、再更新世界模型。这是向完整在线 Dreamer 前进的一步；必须另记新增真实交互预算，不能与固定数据版直接比较样本效率。

## 54.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 54.9 原始论文与官方资料

- [Dreamer V1 作者项目](https://danijar.com/project/dreamer/)
- [Dreamer V2 作者项目](https://danijar.com/project/dreamerv2/)
- [Dreamer V3 作者项目](https://danijar.com/project/dreamerv3/)
- [Dreamer V3 官方代码](https://github.com/danijar/dreamerv3)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
