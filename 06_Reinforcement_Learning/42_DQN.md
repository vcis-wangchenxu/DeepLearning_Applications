# 第 42 章　DQN：从经验回放中学习动作价值

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 42.1 本章要解决什么问题

主实验从零训练 CartPole DQN，默认启用 Double DQN 目标。你将直接看到经验回放、目标网络、ε-greedy 探索和环境终止标记各自负责什么。网络读入四维观测，输出左右两个动作的价值；训练数据来自运行中的智能体，不需要标签文件。

代码给出完整交互、更新、验证选模和最终测试。这里使用低维状态 MLP，不复现原始 Atari 图像预处理、四帧堆叠和大规模训练预算。DQN 的学习机制保持完整。

## 42.2 先看数据与必要原理

### 一条经验需要保存什么

`(state, action, reward, next_state, terminated)` 是一次真实转移。`truncated` 用于决定何时重置环境；此处 CartPole 的 500 步上限是外部限制，因此不把它当成零后继价值的吸收状态。

Double DQN 用在线网络选动作、目标网络估值：

\[
y=r+\gamma(1-d)Q_{\bar\theta}(s',\arg\max_aQ_\theta(s',a)).
\]

普通 DQN 则使用 \(\max_aQ_{\bar\theta}(s',a)\)。目标必须在 `no_grad` 中构造，否则会误把目标网络纳入优化路径。回归采用 Huber 损失；梯度裁剪限制偶发大 TD 误差造成的更新。

经验回放随机打散相关的连续转移，但不能保证数据覆盖充分。目标网络隔一段时间复制在线网络，减少拟合目标随每一步立即变化的幅度。这两个机制都不意味着 loss 应该单调下降：策略变好之后，训练数据分布本身也会变。

## 42.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch42
cd /root/CxW/dl_ch42
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 42.4 完整代码：按顺序保存文件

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
import random
import numpy as np
import torch
import torch.nn.functional as F
from common import args_for, mlp, start_log, save_metrics, check_loss
from common import make_env, evaluate, Replay


def td_loss(net, target, batch, double=True):
    state, action, reward, nxt, terminated = batch
    estimate = net(state).gather(1, action.long()[:, None]).squeeze(1)
    with torch.no_grad():
        if double:
            selected = net(nxt).argmax(1, keepdim=True)
            future = target(nxt).gather(1, selected).squeeze(1)
        else:
            future = target(nxt).max(1).values
        y = reward + 0.99 * (1 - terminated) * future
    return F.smooth_l1_loss(estimate, y)


def main():
    args = args_for("DQN on CartPole")
    device = torch.device(args.device)
    net = mlp(4, 2).to(device)
    target = copy.deepcopy(net).eval()
    if args.smoke:
        batch = [
            torch.randn(8, 4),
            torch.randint(2, (8,)).float(),
            torch.ones(8),
            torch.randn(8, 4),
            torch.zeros(8),
        ]
        check_loss(td_loss(net, target, batch), net)
        assert all(p.grad is None for p in target.parameters())
        return
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-4)
    replay = Replay()
    env = make_env("CartPole-v1", args.seed)
    state, _ = env.reset(seed=args.seed)
    log = start_log(42, args)
    best = -float("inf")
    episode_return = 0.0
    double = args.variant != "dqn"
    last_loss = 0.0
    for step in range(1, args.steps + 1):
        epsilon = max(0.05, 1.0 - step / (args.steps * 0.6))
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                action = int(net(torch.tensor(state, device=device)[None]).argmax())
        nxt, reward, terminated, truncated, _ = env.step(action)
        replay.add(state, action, reward, nxt, terminated)
        state = nxt
        episode_return += reward
        if terminated or truncated:
            log.log(
                {
                    "train/episode_return": episode_return,
                    "exploration/epsilon": epsilon,
                },
                step=step,
            )
            state, _ = env.reset()
            episode_return = 0.0
        if len(replay.data) >= 1000:
            loss = td_loss(net, target, replay.sample(128, device), double)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            optimizer.step()
            last_loss = loss.item()
        if step % 500 == 0:
            target.load_state_dict(net.state_dict())
        if step % 2000 == 0 or step == args.steps:
            result = evaluate(net, device)
            score = result["return_mean"]
            print(step, last_loss, score)
            log.log({"train/td_loss": last_loss, "val/return_mean": score}, step=step)
            if score > best:
                best = score
                torch.save(net.state_dict(), "best.pth")
    net.load_state_dict(torch.load("best.pth", map_location=device, weights_only=True))
    result = evaluate(net, device, seeds=range(2000, 2020))
    result["selected_val_return"] = best
    save_metrics(result)
    log.log(
        {
            "test/return_mean": result["return_mean"],
            "test/return_std": result["return_std"],
        },
        step=args.steps + 1,
    )
    print(result)
    log.finish()
    env.close()


if __name__ == "__main__":
    main()
```

## 42.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

`python main.py --steps 60000 --seed 7` 可增加真实交互预算。每 2000 步在固定的验证种子上评估；最终 20 个测试种子在训练结束后使用，不参与挑选检查点。

## 42.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 42.7 对照实验：每次只改变一个因素

- **DQN 与 Double DQN：** 默认命令是 Double DQN；`python main.py --variant dqn` 使用普通最大目标。固定种子、真实步数和评估种子，对比估值稳定性与回报。不能只凭单个 loss 大小判优。
- **目标更新周期：** 将 500 改成 100 或 2000。过快会削弱目标稳定作用，过慢会让目标陈旧；观察回报曲线，不预设一定方向。
- **错误实现对照：** 在单独副本里将 replay 中的 `terminated` 改成 `terminated or truncated`。解释为何到达时间上限的成功策略会被错误压低末端价值；正式实验保留正确实现。

## 42.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 42.9 原始论文与官方资料

- [DQN 原论文](https://www.nature.com/articles/nature14236)
- [Double DQN 原论文](https://arxiv.org/abs/1509.06461)
- [CartPole 官方环境](https://gymnasium.farama.org/environments/classic_control/cart_pole/)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
