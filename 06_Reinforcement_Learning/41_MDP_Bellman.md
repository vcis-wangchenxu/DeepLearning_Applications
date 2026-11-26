# 第 41 章　从 MDP 到神经网络价值函数

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 41.1 本章要解决什么问题

这一章把“训练一个神经网络”放进决策问题里：输入状态，输出各个动作的长期价值，再根据价值选择动作。主实验使用经典 `FrozenLake-v1`。先用 NumPy 在已知转移模型上计算最优 Q 表，再让小型神经网络拟合 Q 表，比较两种策略的真实成功率。

这个设计把两种误差分开：Bellman 迭代是否收敛，以及神经网络是否准确拟合目标。它不是 DQN；本章利用了环境公开的转移模型，下一章才通过采样经验学习。完成后你能检查状态、动作、奖励、折扣和终止标记是否放在正确位置。

## 41.2 先看数据与必要原理

### 状态、动作与目标

FrozenLake 的观测是格子编号，离散动作是向左、向下、向右、向上。网络输入采用 16 维 one-hot，不把编号 15 当成比编号 1“大十五倍”的连续特征。输出是 `[B,4]`，其中第 a 列表示动作 a 的 Q 值。

\[
Q_{k+1}(s,a)=\sum_{s',r,d}p(s',r,d\mid s,a)
\left[r+\gamma(1-d)\max_{a'}Q_k(s',a')\right].
\]

终止之后没有下一步收益，因此乘以 `1-d`。滑动地面意味着一次动作有多个可能后继，不能只拿最大概率的一个后继代替求期望。每轮更新使用上一轮完整 Q 表，避免原地更新带来难以解释的顺序依赖。停止条件是最大元素变化小于阈值。

神经网络只是压缩近似 `Q_table`：\(L=\|Q_\theta(I)-Q_{table}\|^2\)。只要动作排序被改变，即使均方误差很小也可能改变策略；因此最后还要在环境中评估成功率。这个实验没有从测试轨迹训练，所有监督目标来自已知转移模型。

## 41.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch41
cd /root/CxW/dl_ch41
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 41.4 完整代码：按顺序保存文件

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
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import numpy as np
import torch
from torch import nn
from common import args_for, mlp, start_log, save_metrics, check_loss


def value_iteration(P, states, actions, gamma=0.99, tolerance=1e-10):
    q = np.zeros((states, actions), np.float64)
    residuals = []
    for iteration in range(10000):
        new = np.zeros_like(q)
        for s in range(states):
            for a in range(actions):
                for prob, nxt, reward, done in P[s][a]:
                    new[s, a] += prob * (reward + gamma * (1 - done) * q[nxt].max())
        change = float(np.max(np.abs(new - q)))
        residuals.append(change)
        q = new
        if change < tolerance:
            break
    return q, residuals


def evaluate_frozen(env, action_for_state, first_seed, episodes=300):
    scores = []
    for seed in range(first_seed, first_seed + episodes):
        obs, _ = env.reset(seed=seed)
        total = 0.0
        while True:
            obs, r, terminated, truncated, _ = env.step(action_for_state(obs))
            total += r
            if terminated or truncated:
                break
        scores.append(total)
    return float(np.mean(scores))


def main():
    args = args_for("MDP, Bellman and neural value approximation")
    device = torch.device(args.device)
    model = mlp(16, 4, 64).to(device)
    if args.smoke:
        P = {0: {0: [(1.0, 1, 1.0, True)]}, 1: {0: [(1.0, 1, 0.0, True)]}}
        q, _ = value_iteration(P, 2, 1)
        assert np.allclose(q[:, 0], [1, 0])
        check_loss(model(torch.eye(16)).square().mean(), model)
        return
    import gymnasium as gym

    env = gym.make("FrozenLake-v1", is_slippery=True)
    table, residuals = value_iteration(env.unwrapped.P, 16, 4)
    x = torch.eye(16, device=device)
    target = torch.tensor(table, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    log = start_log(41, args)
    for step, residual in enumerate(residuals):
        log.log({"bellman/residual": residual}, step=step)
    offset = len(residuals)
    for step in range(1500):
        model.train()
        loss = nn.functional.mse_loss(model(x), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            log.log({"fit/mse": loss.item()}, step=offset + step)
    model.eval()
    with torch.no_grad():
        predicted = model(x).cpu().numpy()
    table_rate = evaluate_frozen(env, lambda s: int(table[s].argmax()), 2000)
    network_rate = evaluate_frozen(env, lambda s: int(predicted[s].argmax()), 2000)
    reachable = table.max(1) > 0
    agreement = (table.argmax(1)[reachable] == predicted.argmax(1)[reachable]).mean()
    metrics = {
        "table_success": table_rate,
        "network_success": network_rate,
        "action_agreement_nonzero_value": float(agreement),
        "bellman_iterations": len(residuals),
        "fit_mse": float(loss.item()),
    }
    print(metrics)
    np.save("optimal_q.npy", table)
    torch.save(model.state_dict(), "value_network.pth")
    save_metrics(metrics)
    log.log(metrics, step=offset + 1500)
    log.finish()
    env.close()


if __name__ == "__main__":
    main()
```

## 41.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

本章每个状态都可从已知模型获得监督目标，不需要人为切出少量状态作为“测试集”。真实评估采用独立环境随机种子。`table_success` 是 Q 表策略的经验成功率，`network_success` 是网络策略的经验成功率；二者都不是训练损失。

## 41.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 41.7 对照实验：每次只改变一个因素

- **环境随机性：** 把 `is_slippery=True` 改成 `False`，其余不变。检查 Bellman 收敛轮数、策略和成功率。确定性环境的路径容易理解，随机环境才会体现对未来风险的权衡。
- **折扣率：** 分别使用 `gamma=.9` 与 `.99`，比较 Q 表。不要把 Q 值变大直接解释成策略更好；折扣定义已经改变。
- **逼近容量：** 把隐藏宽度 64 改为 8，记录拟合误差和动作一致率。失败格子的价值相同可能产生并列最优动作，动作不一致不总意味着回报下降。

## 41.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 41.9 原始论文与官方资料

- [Sutton & Barto：强化学习教材](http://incompleteideas.net/book/the-book-2nd.html)
- [FrozenLake 官方环境](https://gymnasium.farama.org/environments/toy_text/frozen_lake/)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
