# 第 45 章　连续控制：DDPG、TD3 与 SAC

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 45.1 本章要解决什么问题

本章在 Pendulum-v1 上用同一套数据流比较三类连续控制算法。动作是区间 [-2,2] 内的扭矩，不能再从两个 logits 里取 argmax。Actor 输出连续动作，Critic 接收状态和动作并输出价值。

默认主实验使用 SAC；`--variant ddpg` 和 `--variant td3` 切换确定性策略版本。代码完整实现经验回放、目标网络软更新、TD3 双 Q 与延迟更新、SAC 重参数采样和 tanh 概率修正。SAC 使用固定熵温度 α=0.2，未实现自动温度调整；这是明确的实验选项，而不是默认最新版算法的所有技巧。

## 45.2 先看数据与必要原理

### 三个算法共用的骨架

状态 `[B,3]` 是 `[cos(theta),sin(theta),angular_velocity]`；动作 `[B,1]`；Q 输入 `[B,4]`。DDPG 的目标是 \(r+\gamma Q_{target}(s',\mu_{target}(s'))\)。TD3 把后继 Q 换成两个 Critic 的最小值，并给 target action 加截断噪声；Actor 每两次 Critic 更新才更新一次。

SAC 使用 \(a=2\tanh(\mu+\sigma\epsilon)\)。其对数概率必须扣除变换的 Jacobian：

\[
\log\pi(a|s)=\log\mathcal N(u;\mu,\sigma)-\sum_j\log[2(1-\tanh^2u_j)].
\]

代码里的小常数防止接近动作边界时取 log(0)。软目标含熵项 \(y=r+\gamma[\min Q'(s',a')-\alpha\log\pi(a'|s')]\)。Pendulum 的结束通常是外部时间上限，价值仍可自举。

更新 Actor 时冻结 Critic 参数，但保留从 Q 的动作输入到 Actor 的梯度。`no_grad()` 会把整条动作梯度也切断，不能用它替代参数冻结。目标网络使用 Polyak 更新：旧目标占 .995、新参数占 .005。

## 45.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch45
cd /root/CxW/dl_ch45
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 45.4 完整代码：按顺序保存文件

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


@torch.no_grad()
def evaluate(actor, device, name="CartPole-v1", seeds=range(1000, 1005)):
    returns = []
    env = make_env(name, 0)
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        total = 0.0
        while True:
            x = torch.as_tensor(obs, dtype=torch.float32, device=device)[None]
            action = actor(x)
            if name == "CartPole-v1":
                action = int(action.argmax(-1).item())
            else:
                action = action.squeeze(0).cpu().numpy().clip(-2, 2)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            if terminated or truncated:
                break
        returns.append(total)
    env.close()
    return {
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "returns": returns,
    }


class Replay:
    def __init__(self, capacity=100000):
        self.data = []
        self.capacity = capacity
        self.pos = 0

    def add(self, state, action, reward, next_state, terminated):
        item = (
            np.array(state, copy=True),
            np.array(action, copy=True),
            reward,
            np.array(next_state, copy=True),
            float(terminated),
        )
        if len(self.data) < self.capacity:
            self.data.append(item)
        else:
            self.data[self.pos] = item
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, n, device):
        rows = random.sample(self.data, n)
        return [
            torch.as_tensor(np.array(col), dtype=torch.float32, device=device)
            for col in zip(*rows)
        ]
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Normal
from common import args_for, mlp, start_log, save_metrics, check_loss
from common import make_env, evaluate, Replay


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp(3, 2)

    def deterministic(self, s):
        return 2 * self.net(s)[:, :1].tanh()

    def sample(self, s):
        mean, log_std = self.net(s).chunk(2, -1)
        dist = Normal(mean, log_std.clamp(-5, 2).exp())
        u = dist.rsample()
        squashed = u.tanh()
        action = 2 * squashed
        logp = (dist.log_prob(u) - torch.log(2 * (1 - squashed.square()) + 1e-6)).sum(
            -1
        )
        return action, logp


def q_value(net, s, a):
    return net(torch.cat([s, a], -1)).squeeze(-1)


@torch.no_grad()
def soft_update(source, target, tau=0.005):
    for p, q in zip(source.parameters(), target.parameters()):
        q.lerp_(p, tau)


def main():
    args = args_for("DDPG TD3 SAC on Pendulum")
    variant = "sac" if args.variant == "default" else args.variant
    assert variant in ("ddpg", "td3", "sac")
    args.variant = variant
    device = torch.device(args.device)
    actor = Actor().to(device)
    q1, q2 = mlp(4, 1).to(device), mlp(4, 1).to(device)
    at, qt1, qt2 = copy.deepcopy(actor), copy.deepcopy(q1), copy.deepcopy(q2)
    if args.smoke:
        s = torch.randn(8, 3)
        a, lp = actor.sample(s)
        assert a.shape == (8, 1) and lp.shape == (8,)
        assert a.abs().max() <= 2
        check_loss((0.2 * lp - q_value(q1, s, a)).mean(), actor)
        return
    critic_params = list(q1.parameters()) + (
        [] if variant == "ddpg" else list(q2.parameters())
    )
    qo = torch.optim.Adam(critic_params, lr=3e-4)
    ao = torch.optim.Adam(actor.parameters(), lr=3e-4)
    replay = Replay()
    env = make_env("Pendulum-v1", args.seed)
    state, _ = env.reset(seed=args.seed)
    log = start_log(45, args)
    best = -float("inf")
    last_ql = 0.0
    last_al = 0.0
    for step in range(1, args.steps + 1):
        if step <= 1000:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                x = torch.tensor(state, device=device)[None]
                action = (
                    actor.sample(x)[0] if variant == "sac" else actor.deterministic(x)
                )
                action = action[0].cpu().numpy()
            if variant != "sac":
                action = action + np.random.normal(0, 0.2, size=1)
            action = np.clip(action, -2, 2).astype(np.float32)
        nxt, r, term, trunc, _ = env.step(action)
        replay.add(state, action, r, nxt, term)
        state = nxt
        if term or trunc:
            state, _ = env.reset()
        if len(replay.data) >= 1000:
            s, a, r, ns, done = replay.sample(128, device)
            with torch.no_grad():
                if variant == "sac":
                    na, nlp = actor.sample(ns)
                    future = (
                        torch.minimum(q_value(qt1, ns, na), q_value(qt2, ns, na))
                        - 0.2 * nlp
                    )
                else:
                    na = at.deterministic(ns)
                    if variant == "td3":
                        na = (na + (torch.randn_like(na) * 0.4).clamp(-1, 1)).clamp(
                            -2, 2
                        )
                    future = q_value(qt1, ns, na)
                    if variant == "td3":
                        future = torch.minimum(future, q_value(qt2, ns, na))
                target = r + 0.99 * (1 - done) * future
            qloss = F.mse_loss(q_value(q1, s, a), target)
            if variant != "ddpg":
                qloss = qloss + F.mse_loss(q_value(q2, s, a), target)
            qo.zero_grad()
            qloss.backward()
            qo.step()
            last_ql = qloss.item()
            if variant != "td3" or step % 2 == 0:
                for p in critic_params:
                    p.requires_grad_(False)
                if variant == "sac":
                    pa, lp = actor.sample(s)
                    aloss = (
                        0.2 * lp - torch.minimum(q_value(q1, s, pa), q_value(q2, s, pa))
                    ).mean()
                else:
                    aloss = -q_value(q1, s, actor.deterministic(s)).mean()
                ao.zero_grad()
                aloss.backward()
                ao.step()
                last_al = aloss.item()
                for p in critic_params:
                    p.requires_grad_(True)
                soft_update(actor, at)
                soft_update(q1, qt1)
                soft_update(q2, qt2)
        if step % 2000 == 0 or step == args.steps:
            result = evaluate(actor.deterministic, device, "Pendulum-v1")
            log.log(
                {
                    "train/critic_loss": last_ql,
                    "train/actor_loss": last_al,
                    "val/return_mean": result["return_mean"],
                },
                step=step,
            )
            print(step, result["return_mean"])
            if result["return_mean"] > best:
                best = result["return_mean"]
                torch.save(actor.state_dict(), "best_actor.pth")
    actor.load_state_dict(
        torch.load("best_actor.pth", map_location=device, weights_only=True)
    )
    result = evaluate(actor.deterministic, device, "Pendulum-v1", range(2000, 2020))
    save_metrics(result)
    log.log({"test/return_mean": result["return_mean"]}, step=args.steps + 1)
    torch.save({"q1": q1.state_dict(), "q2": q2.state_dict()}, "last_critics.pth")
    log.finish()
    env.close()


if __name__ == "__main__":
    main()
```

## 45.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

默认 30000 个交互步只用于建立可观察的学习过程。三算法的 Q loss 数值尺度不同；把“最低 loss”当成算法排名没有意义。`last_critics.pth` 是最后训练状态，不与最佳 Actor 组成继续训练检查点；本章不提供断点续训。

## 45.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 45.7 对照实验：每次只改变一个因素

- **三算法对照：** 分别运行 `--variant ddpg`、`--variant td3`、`--variant sac`，对齐真实步数、网络宽度和评估种子。SAC 的训练策略随机，评估使用均值经过 tanh 的确定性动作。
- **SAC 温度：** 把两处 `.2*logp` 系数同时改为 `.05` 或 `.5`。记录动作覆盖范围和真实回报。只改 Actor 不改目标 Q 会得到不一致的目标。
- **TD3 的三个组件：** 分别取消 target action noise、取消延迟、把 min Q 改成 Q1，形成三个单因素实验。不要一次全取消后声称发现了某一个组件的作用。

## 45.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 45.9 原始论文与官方资料

- [DDPG 原论文](https://arxiv.org/abs/1509.02971)
- [TD3 原论文](https://arxiv.org/abs/1802.09477)
- [SAC 原论文](https://arxiv.org/abs/1801.01290)
- [Pendulum 环境](https://gymnasium.farama.org/environments/classic_control/pendulum/)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
