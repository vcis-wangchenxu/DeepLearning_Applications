# 第 52 章　RSSM：把记忆状态与随机状态结合起来

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 52.1 本章要解决什么问题

本章实现 recurrent state-space model。环境仍是 Pendulum，但网络只能看到 cos(theta)、sin(theta)，角速度被遮住；它必须从历史观测和动作中推断运动状态。模型同时保留确定性 GRU 记忆 h 和随机潜变量 z。

完整实验训练观测重建、奖励预测和后验—先验 KL。先验只根据历史和动作预测，后验还可以读取新观测。最终从几步真实观测校准状态后，转入没有新观测的开环预测。此处采用低维观测与连续高斯潜变量，不包含像素解码器。

## 52.2 先看数据与必要原理

### 一次状态更新中的两条路径

\[
h_{t+1}=GRU(h_t,[z_t,a_t]),\quad
p(z_{t+1}|h_{t+1}),\quad q(z_{t+1}|h_{t+1},o_{t+1}).
\]

训练时使用后验采样 z，重建可见观测并预测该次转移的奖励。想象时没有新观测，只能使用先验。把后验一路用于“开环预测”会偷偷读取未来，导致虚假的世界模型成绩。

这里 h 是 64 维、z 是 8 维、拼接特征 72 维。输入动作除以 2；奖励先除以 10 计算训练损失。目标是重建损失 + 奖励损失 + 0.1 KL，KL 每个样本在潜变量维求和后设置 1 nat 下限。这是明确加权的教学目标，不把三个项的数值都解释为同一单位。

下限只在 KL 很小时屏蔽进一步压缩的梯度，不表示要求 KL 始终精确等于 1。固定权重和 free-nats 仍可能发生后验坍塌，需同时观察重建、奖励和 KL。

## 52.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch52
cd /root/CxW/dl_ch52
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 52.4 完整代码：按顺序保存文件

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
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import numpy as np
import torch
from common import args_for, start_log, save_metrics, check_loss
from common import collect_pendulum, split_trajectories, sequence_batch
from common import RSSM, train_rssm, rssm_rollout_error


def main():
    args = args_for("Recurrent state space model")
    device = torch.device(args.device)
    model = RSSM().to(device)
    if args.smoke:
        obs = torch.randn(4, 7, 3)
        actions = torch.randn(4, 6, 1)
        rewards = torch.randn(4, 6)
        loss, parts = model.loss(obs, actions, rewards)
        check_loss(loss, model)
        h, z = model.initial(obs[:, 0])
        h, z, p, q, pred, reward = model.step(h, z, actions[:, 0], sample=False)
        assert pred.shape == (4, 2) and reward.shape == (4,)
        return
    train, val, test = split_trajectories(collect_pendulum(args.episodes, args.seed))
    log = start_log(52, args)
    best = train_rssm(model, train, val, args, log)
    with torch.no_grad():
        loss, parts = model.loss(*sequence_batch(test, 64, 20, device))
    curve = rssm_rollout_error(model, test, device, horizon=30)
    metrics = {
        "test_total_loss": float(loss),
        "best_val_loss": best,
        "test_parts": parts,
        "open_loop_mse_by_horizon": curve,
    }
    save_metrics(metrics)
    print(metrics)
    log.log(
        {
            "test/loss": float(loss),
            "test/mse_h1": curve[0],
            "test/mse_h15": curve[14],
            "test/mse_h30": curve[29],
        },
        step=args.epochs + 1,
    )
    log.finish()


if __name__ == "__main__":
    main()
```

## 52.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

正式运行结束时 `open_loop_mse_by_horizon` 是从第 1 到第 30 个预测时刻的误差，不是 30 个独立模型的成绩。训练重建只比较可见的两个角度分量；代码从未把真实角速度作为后验输入。

## 52.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 52.7 对照实验：每次只改变一个因素

- **记忆是否有用：** 在副本中每一步把 h 清零，保持后验仍可见当前角度。此时模型失去稳定速度估计来源；看多步误差和奖励预测是否恶化。
- **KL 权重：** 把 `.1*kl_loss` 改成 `.01` 或 `1.0`，同时观察三项损失。重建改善但先验滚动退化，说明后验可能承载了先验难以预测的信息。
- **校准长度：** `burnin=5` 改成 0、15。对于部分可观测输入，多几步真实观测可能更好地识别隐藏速度，但会减少剩余预测窗口。固定总数据长度再比较。

## 52.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 52.9 原始论文与官方资料

- [PlaNet / RSSM 原论文](https://arxiv.org/abs/1811.04551)
- [PlaNet 官方项目](https://danijar.com/project/planet/)
- [Dreamer V1 连续潜变量模型](https://danijar.com/project/dreamer/)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
