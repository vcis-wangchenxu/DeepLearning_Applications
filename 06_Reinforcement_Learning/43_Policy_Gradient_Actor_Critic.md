# 第 43 章　策略梯度与 Actor–Critic

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 43.1 本章要解决什么问题

这一章直接学习动作概率。主实验在 CartPole 上比较带价值基线的 REINFORCE 与一步 Actor–Critic。Actor 负责选择动作，Critic 估计长期回报；二者共用一个特征网络，但承担不同损失。

先运行默认的整条轨迹回报基线版本，再运行 `--variant a2c` 的一步 TD 版本。前者直观地使用观测到的后续奖励，后者引入自举、更新方差更小但可能带来价值近似偏差。本章不是多进程 A3C，也未实现并行采样版 A2C。

## 43.2 先看数据与必要原理

### 网络输出与梯度方向

Actor 输出 logits `[B,2]`，通过 `Categorical(logits=...)` 采样。Critic 输出 `[B]`。对一条转移，\(\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)\)。策略损失为

\[
L_\pi=-\mathbb E[\log\pi_\theta(a_t|s_t)\,\operatorname{stopgrad}(A_t)]-\beta H(\pi_\theta).
\]

`advantage.detach()` 很关键：策略优化只需要改变动作概率，不该顺着同一个优势值把价值基线也“调大”。Critic 单独拟合 return。熵项鼓励保留探索，过大会让策略长期随机。

默认 `return` 从轨迹末端向前计算。真正终止时末端价值是零；如果是时间截断，则从最后一个真实观测的 Critic 值自举。一步模式则只用相邻状态 TD 目标。本章使用价值基线的 REINFORCE，不是无基线 Monte Carlo 估计；这个差异应在实验记录中注明。

## 43.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch43
cd /root/CxW/dl_ch43
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 43.4 完整代码：按顺序保存文件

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
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Categorical
from common import args_for, mlp, start_log, save_metrics, check_loss
from common import make_env, evaluate


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        self.policy = nn.Linear(64, 2)
        self.value = nn.Linear(64, 1)

    def forward(self, x):
        h = self.body(x)
        return self.policy(h), self.value(h).squeeze(-1)


def objective(model, states, actions, targets):
    logits, values = model(states)
    dist = Categorical(logits=logits)
    advantage = targets - values
    policy_loss = -(dist.log_prob(actions) * advantage.detach()).mean()
    value_loss = 0.5 * advantage.square().mean()
    entropy = dist.entropy().mean()
    return policy_loss + value_loss - 0.01 * entropy, entropy


def main():
    args = args_for("Policy gradient and actor critic")
    device = torch.device(args.device)
    model = ActorCritic().to(device)
    if args.smoke:
        loss, _ = objective(
            model, torch.randn(8, 4), torch.randint(2, (8,)), torch.randn(8)
        )
        check_loss(loss, model)
        return
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    env = make_env("CartPole-v1", args.seed)
    obs, _ = env.reset(seed=args.seed)
    log = start_log(43, args)
    steps, best = 0, -float("inf")
    while steps < args.steps:
        states, actions, rewards, next_states, terminateds = [], [], [], [], []
        ended = False
        while not ended and steps < args.steps:
            state = torch.tensor(obs, device=device)[None]
            with torch.no_grad():
                logits, _ = model(state)
                action = int(Categorical(logits=logits).sample())
            nxt, reward, terminated, truncated, _ = env.step(action)
            states.append(obs.copy())
            actions.append(action)
            rewards.append(reward)
            next_states.append(nxt.copy())
            terminateds.append(terminated)
            obs = nxt
            steps += 1
            ended = terminated or truncated
        s = torch.tensor(np.asarray(states), device=device)
        a = torch.tensor(actions, device=device)
        r = torch.tensor(rewards, device=device)
        ns = torch.tensor(np.asarray(next_states), device=device)
        terminal = torch.tensor(terminateds, device=device, dtype=torch.float32)
        with torch.no_grad():
            _, next_value = model(ns)
            if args.variant == "a2c":
                target = r + 0.99 * (1 - terminal) * next_value
            else:
                bootstrap = next_value[-1] * (1 - terminal[-1])
                returns = []
                for i in reversed(range(len(r))):
                    bootstrap = r[i] + 0.99 * (1 - terminal[i]) * bootstrap
                    returns.append(bootstrap)
                target = torch.stack(returns[::-1])
        loss, entropy = objective(model, s, a, target)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        log.log(
            {
                "train/loss": loss.item(),
                "train/entropy": entropy.item(),
                "train/segment_reward": float(r.sum()),
            },
            step=steps,
        )
        if ended:
            obs, _ = env.reset()
        if steps // 2000 != (steps - len(rewards)) // 2000 or steps == args.steps:
            result = evaluate(lambda x: model(x)[0], device)
            print(steps, result["return_mean"])
            log.log({"val/return_mean": result["return_mean"]}, step=steps)
            if result["return_mean"] > best:
                best = result["return_mean"]
                torch.save(model.state_dict(), "best.pth")
    model.load_state_dict(
        torch.load("best.pth", map_location=device, weights_only=True)
    )
    result = evaluate(lambda x: model(x)[0], device, seeds=range(2000, 2020))
    save_metrics(result)
    log.log({"test/return_mean": result["return_mean"]}, step=steps + 1)
    log.finish()
    env.close()


if __name__ == "__main__":
    main()
```

## 43.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

每个 episode 或最后一段采样后执行一次更新，因此两种 variant 的更新频率相同。本节刻意不增加复杂 replay；旧策略生成的数据若反复用于普通策略梯度，会引入 off-policy 偏差。

## 43.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 43.7 对照实验：每次只改变一个因素

- **回报与一步 TD：** 对照默认版本和 `--variant a2c`，看相同真实步数下回报的方差。一步目标可能更依赖 Critic 质量，低方差不保证更高最终回报。
- **熵系数：** 将 `.01` 改成 `0` 和 `.03`，同时看 `train/entropy` 与 `val/return_mean`。熵快速降为零但回报很低，说明策略可能过早固化。
- **梯度基线：** 在实验副本里删除 Critic 损失并把 advantage 换成 target，得到无基线估计。比较多个种子的波动，而不是仅比较一次训练最快上升阶段。

## 43.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 43.9 原始论文与官方资料

- [策略梯度原始推导](https://papers.nips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)
- [Asynchronous Actor-Critic 原论文](https://arxiv.org/abs/1602.01783)
- [Spinning Up：VPG](https://spinningup.openai.com/en/latest/algorithms/vpg.html)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
