# 第 44 章　PPO：在可控更新范围内复用采样数据

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 44.1 本章要解决什么问题

主实验实现 CartPole PPO-Clip：固定长度 rollout、GAE 优势、mini-batch 多轮更新、熵项、价值回归和独立评估。对照上一类策略梯度，你会看到为什么 PPO 能对同一批新数据做几次优化，以及为什么不能无限重用。

这是离散动作、单环境的完整 PPO 教学实现；不含并行环境、循环网络、观测归一化或 Atari 视觉网络。重点是把 old log-prob、优势和价值目标在采样结束时固定下来。

## 44.2 先看数据与必要原理

### 比率、裁剪和 GAE

\[
r_t(\theta)=\exp(\log\pi_\theta(a_t|s_t)-\log\pi_{old}(a_t|s_t)),\quad
L_\pi=-\mathbb E[\min(r_tA_t,\operatorname{clip}(r_t,1-\epsilon,1+\epsilon)A_t)].
\]

最小值同时处理正、负优势，不能无条件只取裁剪后的项。GAE 使用 TD 残差向后累积：\(A_t=\delta_t+\gamma\lambda m_tA_{t+1}\)。其中自举目标里的 mask 是 `1-terminated`；优势递推跨 episode 的 mask 则是 `1-(terminated or truncated)`。二者不能混成一个标记。

当固定 rollout 在一个未结束 episode 中间停止，最后一步仍从 next observation 的 value 自举，但不越过当前采样边界继续累加。`old_logp`、advantage 和 return 都不带计算图。优化几轮后，新旧策略已经有差别，应收集新数据；记录近似 KL 和 clip fraction 能帮助理解更新幅度。

## 44.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch44
cd /root/CxW/dl_ch44
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 44.4 完整代码：按顺序保存文件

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
from torch.distributions import Categorical
from common import args_for, start_log, save_metrics, check_loss, make_env, evaluate


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        self.pi = nn.Linear(64, 2)
        self.v = nn.Linear(64, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def ppo_loss(net, state, action, old_logp, advantage, returns):
    logits, value = net(state)
    dist = Categorical(logits=logits)
    logp = dist.log_prob(action)
    ratio = (logp - old_logp).exp()
    clipped = ratio.clamp(0.8, 1.2)
    policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    loss = (
        policy + 0.5 * (value - returns).square().mean() - 0.01 * dist.entropy().mean()
    )
    with torch.no_grad():
        approx_kl = ((ratio - 1) - (logp - old_logp)).mean()
        clip_fraction = ((ratio - 1).abs() > 0.2).float().mean()
    return loss, approx_kl, clip_fraction


def main():
    args = args_for("PPO-Clip and GAE")
    device = torch.device(args.device)
    net = Network().to(device)
    if args.smoke:
        s = torch.randn(8, 4)
        a = torch.randint(2, (8,))
        old = Categorical(logits=net(s)[0]).log_prob(a).detach()
        loss, _, _ = ppo_loss(net, s, a, old, torch.randn(8), torch.randn(8))
        check_loss(loss, net)
        return
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-4)
    env = make_env("CartPole-v1", args.seed)
    obs, _ = env.reset(seed=args.seed)
    log = start_log(44, args)
    steps, best = 0, -float("inf")
    while steps < args.steps:
        rows = []
        for _ in range(min(512, args.steps - steps)):
            with torch.no_grad():
                logits, value = net(torch.tensor(obs, device=device)[None])
                dist = Categorical(logits=logits)
                action = dist.sample()
            nxt, r, term, trunc, _ = env.step(int(action))
            with torch.no_grad():
                nv = net(torch.tensor(nxt, device=device)[None])[1].item()
            rows.append(
                (
                    obs.copy(),
                    int(action),
                    r,
                    term,
                    term or trunc,
                    value.item(),
                    nv,
                    dist.log_prob(action).item(),
                )
            )
            obs = nxt
            if term or trunc:
                obs, _ = env.reset()
            steps += 1
        states, actions, rewards, terms, ends, values, next_values, old_logp = zip(
            *rows
        )
        advantages = np.zeros(len(rows), np.float32)
        gae = 0.0
        for i in reversed(range(len(rows))):
            delta = rewards[i] + 0.99 * (1 - terms[i]) * next_values[i] - values[i]
            gae = delta + 0.99 * 0.95 * (1 - ends[i]) * gae
            advantages[i] = gae
        returns = advantages + np.asarray(values, np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        tensors = [
            torch.tensor(np.asarray(x), device=device)
            for x in (states, actions, old_logp, advantages, returns)
        ]
        tensors[1] = tensors[1].long()
        tensors = [x.float() if i != 1 else x for i, x in enumerate(tensors)]
        losses, kls, clips = [], [], []
        for epoch in range(4):
            order = torch.randperm(len(rows), device=device)
            for indices in order.split(64):
                loss, kl, clip = ppo_loss(net, *[x[indices] for x in tensors])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()
                losses.append(loss.item())
                kls.append(kl.item())
                clips.append(clip.item())
        result = evaluate(lambda x: net(x)[0], device)
        metrics = {
            "train/loss": float(np.mean(losses)),
            "train/approx_kl": float(np.mean(kls)),
            "train/clip_fraction": float(np.mean(clips)),
            "val/return_mean": result["return_mean"],
        }
        log.log(metrics, step=steps)
        print(steps, metrics)
        if result["return_mean"] > best:
            best = result["return_mean"]
            torch.save(net.state_dict(), "best.pth")
    net.load_state_dict(torch.load("best.pth", map_location=device, weights_only=True))
    result = evaluate(lambda x: net(x)[0], device, seeds=range(2000, 2020))
    save_metrics(result)
    log.log({"test/return_mean": result["return_mean"]}, step=steps + 1)
    log.finish()
    env.close()


if __name__ == "__main__":
    main()
```

## 44.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

默认每次 512 个真实转移。为了让代码流程容易核对，本章每次更新后都验证；研究实验可降低验证频率，但固定验证种子和训练预算。`--steps` 是主要采样预算。

## 44.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 44.7 对照实验：每次只改变一个因素

- **重复更新次数：** 把 4 轮改为 1 轮或 12 轮。查看 KL 与 clip fraction，而不仅是优化后的 loss；大幅更新可能使下次采样表现恶化。
- **GAE λ：** 将 `.95` 改为 `0` 与 `1`。λ=0 接近一步 TD，λ=1 更接近长回报。固定 rollout 和随机种子比较方差。
- **裁剪宽度：** `.8,1.2` 改为 `.9,1.1`。同时修改 clip fraction 判定阈值为 `.1`，否则图表会记录错误含义。

## 44.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 44.9 原始论文与官方资料

- [PPO 原论文](https://arxiv.org/abs/1707.06347)
- [GAE 原论文](https://arxiv.org/abs/1506.02438)
- [PPO 官方教学实现](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
