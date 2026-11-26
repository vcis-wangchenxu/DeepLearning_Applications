# 第 55 章　MuZero 与 EfficientZero：学习可用于搜索的模型

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 55.1 本章要解决什么问题

本章实现 CartPole 上的 MuZero 核心闭环：表征网络把观测编码成潜状态；动力学网络预测下一潜状态与奖励；预测网络给出策略先验和价值；MCTS 在学习到的模型里搜索，再用访问次数监督策略。

主实验使用低维状态、有限 episode 回报和小型 PUCT 搜索。`--variant consistent` 增加相邻真实观测的潜状态一致性项，用于理解 EfficientZero 的一项设计动机；它没有 EfficientZero 的 value-prefix、off-policy correction 和完整重分析，因此这个开关不能称为 EfficientZero 复现。

## 55.2 先看数据与必要原理

### 搜索不是调用真实环境试动作

模型由三部分组成：\(h=f(o)\)、\((h',\hat r)=g(h,a)\)、\((\pi,v)=p(h)\)。搜索树只调用 g 和 p，不允许读取环境内部状态或在真实环境回退。PUCT 用价值与先验探索项共同选边：

\[
a^*=\arg\max_a\left[Q(s,a)+cP(s,a)\frac{\sqrt{1+\sum_bN(s,b)}}{1+N(s,a)}\right].
\]

本例把奖励除以 100，以减小 reward/value 回归的尺度。搜索产生的动作访问分布作为策略目标，不是把网络自己 softmax 原样当标签。轨迹结束后计算折扣回报，再训练多步展开。

CartPole 的 500 步上限在本章定义为有限时域任务的一部分，并把剩余时间作为第 5 维输入。于是到达该时限时回报目标可归零；这与忽略剩余时间、把上限当外部截断的持续任务定义不同。该设定必须在比较表中单列。

## 55.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch55
cd /root/CxW/dl_ch55
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 55.4 完整代码：按顺序保存文件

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
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import args_for, mlp, start_log, save_metrics, check_loss, make_env


class MuNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.repr = nn.Sequential(mlp(5, 32, 64), nn.Tanh())
        self.dynamics = nn.Sequential(mlp(34, 32, 64), nn.Tanh())
        self.reward = mlp(34, 1, 64)
        self.policy = nn.Linear(32, 2)
        self.value = mlp(32, 1, 64)

    def prediction(self, h):
        return self.policy(h), self.value(h).squeeze(-1)

    def transition(self, h, a):
        x = torch.cat([h, F.one_hot(a, 2).float()], -1)
        return self.dynamics(x), self.reward(x).squeeze(-1)


class Node:
    def __init__(self, h, prior, reward=0.0):
        self.h = h
        self.prior = prior
        self.reward = reward
        self.n = np.zeros(2)
        self.w = np.zeros(2)
        self.children = {}


@torch.no_grad()
def search(model, state, device, training=False, simulations=24):
    h = model.repr(torch.tensor(state, device=device)[None])
    logits, _ = model.prediction(h)
    prior = logits.softmax(-1)[0].cpu().numpy()
    if training:
        prior = 0.75 * prior + 0.25 * np.random.dirichlet([0.3, 0.3])
    root = Node(h, prior)
    for _ in range(simulations):
        node = root
        path = []
        while True:
            q = node.w / np.maximum(node.n, 1)
            bonus = 1.5 * node.prior * np.sqrt(1 + node.n.sum()) / (1 + node.n)
            action = int(np.argmax(q + bonus))
            path.append((node, action))
            if action not in node.children:
                latent, reward = model.transition(
                    node.h, torch.tensor([action], device=device)
                )
                lp, value = model.prediction(latent)
                child = Node(latent, lp.softmax(-1)[0].cpu().numpy(), float(reward))
                node.children[action] = child
                leaf = float(value)
                break
            node = node.children[action]
        for parent, action in reversed(path):
            leaf = parent.children[action].reward + 0.99 * leaf
            parent.n[action] += 1
            parent.w[action] += leaf
    return root.n / root.n.sum()


def state_with_time(obs, t):
    return np.concatenate([obs, np.array([1 - t / 500], np.float32)]).astype(np.float32)


def collect_episode(model, device, seed, training):
    env = make_env("CartPole-v1", seed)
    obs, _ = env.reset(seed=seed)
    states = [state_with_time(obs, 0)]
    actions = []
    rewards = []
    policies = []
    while True:
        pi = search(model, states[-1], device, training)
        action = int(np.random.choice(2, p=pi)) if training else int(pi.argmax())
        obs, r, term, trunc, _ = env.step(action)
        actions.append(action)
        rewards.append(r / 100)
        policies.append(pi)
        states.append(state_with_time(obs, len(actions)))
        if term or trunc:
            break
    env.close()
    values = np.zeros(len(states), np.float32)
    for t in reversed(range(len(actions))):
        values[t] = rewards[t] + 0.99 * values[t + 1]
    return (
        np.asarray(states),
        np.asarray(actions),
        np.asarray(rewards, np.float32),
        np.asarray(policies, np.float32),
        values,
    )


def sample_batch(episodes, device, batch=16, length=5):
    ss = np.zeros((batch, length + 1, 5), np.float32)
    aa = np.zeros((batch, length), np.int64)
    rr = np.zeros((batch, length), np.float32)
    pp = np.zeros((batch, length + 1, 2), np.float32)
    vv = np.zeros((batch, length + 1), np.float32)
    vm = np.zeros_like(vv)
    pm = np.zeros_like(vv)
    for b in range(batch):
        s, a, r, p, v = random.choice(episodes)
        start = random.randrange(len(a))
        for k in range(length + 1):
            idx = start + k
            if idx <= len(a):
                ss[b, k] = s[idx]
                vv[b, k] = v[idx]
                vm[b, k] = 1
            if idx < len(a):
                pp[b, k] = p[idx]
                pm[b, k] = 1
                if k < length:
                    aa[b, k] = a[idx]
                    rr[b, k] = r[idx]
    return [torch.tensor(x, device=device) for x in (ss, aa, rr, pp, vv, vm, pm)]


def loss_for(model, batch, consistent=False):
    s, a, r, p, v, vm, pm = batch
    h = model.repr(s[:, 0])
    loss = 0.0
    for k in range(a.size(1) + 1):
        logits, value = model.prediction(h)
        value_loss = ((value - v[:, k]).square() * vm[:, k]).sum() / vm[
            :, k
        ].sum().clamp_min(1)
        policy_loss = (
            -(p[:, k] * logits.log_softmax(-1)).sum(-1) * pm[:, k]
        ).sum() / pm[:, k].sum().clamp_min(1)
        loss = loss + value_loss + policy_loss
        if k < a.size(1):
            nxt, pred_r = model.transition(h, a[:, k])
            loss = loss + ((pred_r - r[:, k]).square() * pm[:, k]).sum() / pm[
                :, k
            ].sum().clamp_min(1)
            if consistent:
                target = model.repr(s[:, k + 1]).detach()
                error = 1 - F.cosine_similarity(nxt, target, -1)
                loss = loss + 0.1 * (error * pm[:, k]).sum() / pm[:, k].sum().clamp_min(
                    1
                )
            h = nxt
    return loss / (a.size(1) + 1)


def main():
    args = args_for("MuZero core and latent consistency")
    device = torch.device(args.device)
    model = MuNet().to(device)
    if args.smoke:
        b, t = 4, 3
        batch = [
            torch.randn(b, t + 1, 5),
            torch.randint(2, (b, t)),
            torch.randn(b, t),
            torch.full((b, t + 1, 2), 0.5),
            torch.randn(b, t + 1),
            torch.ones(b, t + 1),
            torch.ones(b, t + 1),
        ]
        check_loss(loss_for(model, batch, True), model)
        pi = search(model, np.zeros(5, np.float32), device, simulations=4)
        assert np.isclose(pi.sum(), 1)
        return
    log = start_log(55, args)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    episodes = []
    steps = 0
    best = -1.0
    number = 0
    while steps < args.steps:
        episode = collect_episode(model, device, args.seed + number, True)
        episodes.append(episode)
        steps += len(episode[1])
        number += 1
        episodes = episodes[-200:]
        for _ in range(20):
            loss = loss_for(
                model, sample_batch(episodes, device), args.variant == "consistent"
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        log.log(
            {"train/search_return": len(episode[1]), "train/model_loss": loss.item()},
            step=steps,
        )
        if number % 20 == 0 or steps >= args.steps:
            returns = [
                len(collect_episode(model, device, s, False)[1])
                for s in range(1000, 1003)
            ]
            val = float(np.mean(returns))
            log.log({"val/return_mean": val}, step=steps)
            if val > best:
                best = val
                torch.save(model.state_dict(), "best.pth")
    model.load_state_dict(
        torch.load("best.pth", map_location=device, weights_only=True)
    )
    returns = [
        len(collect_episode(model, device, s, False)[1]) for s in range(2000, 2005)
    ]
    metrics = {
        "test_return_mean": float(np.mean(returns)),
        "returns": returns,
        "actual_environment_steps": steps,
    }
    save_metrics(metrics)
    print(metrics)
    log.log({"test/return_mean": metrics["test_return_mean"]}, step=steps + 1)
    log.finish()


if __name__ == "__main__":
    main()
```

## 55.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

一次完整 episode 结束后才计算回报目标，因此实际交互步数可能略超过 `--steps`；最终 metrics 会记录真实值。本章 MCTS 不带终止头，有限时域的边界由训练目标与时间输入学习，属于小型教学模型的限制。

## 55.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 55.7 对照实验：每次只改变一个因素

- **搜索预算：** 把 simulations=24 改为 8、64，固定模型检查点评估。更多搜索可能强化模型偏差，务必看真实回报以及每个动作耗时。
- **一致性项：** 对照默认和 `--variant consistent`，分析真实下一观测编码与预测潜状态的差异。这只是 EfficientZero 风格的一项消融，不是两种完整算法的公平排名。
- **搜索与网络先验：** 在评估函数中把动作改成 representation 后 policy 的 argmax，观察搜索额外贡献。该对照仍读取同一个有限时域时间特征。

## 55.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 55.9 原始论文与官方资料

- [MuZero 原论文](https://arxiv.org/abs/1911.08265)
- [MuZero 作者算法资料](https://deepmind.google/blog/muzero-mastering-go-chess-shogi-and-atari-without-rules/)
- [EfficientZero 原论文](https://arxiv.org/abs/2111.00210)
- [EfficientZero 官方实现](https://github.com/YeWR/EfficientZero)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
