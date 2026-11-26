# 第 58 章　多智能体世界模型：联合预测、交互与团队规划

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 58.1 本章要解决什么问题

本章学习两智能体的联合动力学与团队奖励，并用联合 CEM 规划动作。数据来自两个 Pendulum 组成的教学包装环境：物理过程分别运行，团队奖励额外惩罚两个摆角不一致。代码明确区分“动力学独立”和“奖励耦合”。

模型使用共享 token 编码与 self-attention 交换智能体信息，同时预测每个智能体的状态增量和全局团队奖励。完整实验包括数据采集、按团队轨迹划分、训练、预测评估和真实团队控制。规划器读取联合状态，因此这是集中式规划；它不会自动产生分散执行的多智能体策略。

## 58.2 先看数据与必要原理

### 把智能体作为 token

状态 `[B,N,3]`，动作 `[B,N,1]`，编码后 `[B,N,64]`。attention 在 N 轴交互，不在 batch 轴混合样本。共享网络没有固定智能体位置嵌入，所以在同时交换状态和动作的智能体顺序后，预测应跟着交换，团队奖励应保持不变。

损失是每个智能体标准化状态增量 MSE 加团队奖励 MSE。本例共享奖励为平均环境奖励减去角差的平方惩罚。环境动力学仍独立，所以不能从这个数据集宣称学到了真实物理相互作用；它恰好允许比较 attention 是否因不必要的复杂度而过拟合。

联合规划的每个候选是 `[H,N]` 动作序列；候选数随智能体数量不自动增长会导致搜索覆盖快速稀疏。能在 N=2 上工作，不代表同样 CEM 配置可扩展到几十个智能体。

## 58.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch58
cd /root/CxW/dl_ch58
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 58.4 完整代码：按顺序保存文件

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
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import args_for, mlp, start_log, save_metrics, check_loss, make_env


class TeamPendulum:
    def __init__(self, seed):
        self.envs = [make_env("Pendulum-v1", seed + i) for i in range(2)]

    def reset(self, seed):
        return np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(self.envs)])

    def step(self, actions):
        rows = [e.step(a) for e, a in zip(self.envs, actions)]
        obs = np.stack([x[0] for x in rows])
        angles = np.arctan2(obs[:, 1], obs[:, 0])
        difference = np.arctan2(
            np.sin(angles[0] - angles[1]), np.cos(angles[0] - angles[1])
        )
        reward = float(np.mean([x[1] for x in rows]) - 0.5 * difference**2)
        return obs, reward, any(x[2] or x[3] for x in rows)

    def close(self):
        for env in self.envs:
            env.close()


def collect(count, seed):
    env = TeamPendulum(seed)
    trajectories = []
    for ep in range(count):
        obs = env.reset(seed + ep * 10)
        states = [obs.copy()]
        actions = []
        rewards = []
        while True:
            a = np.stack([e.action_space.sample() for e in env.envs])
            obs, r, done = env.step(a)
            states.append(obs.copy())
            actions.append(a)
            rewards.append(r)
            if done:
                break
        trajectories.append(
            (
                np.asarray(states, np.float32),
                np.asarray(actions, np.float32),
                np.asarray(rewards, np.float32),
            )
        )
    env.close()
    return trajectories


def flatten(rows, device):
    arrays = [
        np.concatenate([row[0][:-1] for row in rows]),
        np.concatenate([row[1] for row in rows]),
        np.concatenate([row[0][1:] for row in rows]),
        np.concatenate([row[2] for row in rows]),
    ]
    return [torch.tensor(a, device=device) for a in arrays]


class JointWorld(nn.Module):
    def __init__(self, mean, std, dmean, dstd, attention=True):
        super().__init__()
        for name, x in zip(["mean", "std", "dmean", "dstd"], [mean, std, dmean, dstd]):
            self.register_buffer(name, x.clone())
        self.encoder = mlp(4, 64, 64)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.state_head = nn.Linear(64, 3)
        self.reward_head = mlp(64, 1, 64)
        self.use_attention = attention

    def forward(self, state, action):
        x = self.encoder(torch.cat([(state - self.mean) / self.std, action / 2], -1))
        if self.use_attention:
            x = x + self.attention(x, x, x, need_weights=False)[0]
        delta = self.state_head(x)
        reward = self.reward_head(x.mean(1)).squeeze(-1) * 10
        return state + self.dmean + self.dstd * delta, reward

    def loss(self, s, a, ns, r):
        pred, reward = self(s, a)
        return ((pred - ns) / self.dstd).square().mean() + F.mse_loss(
            reward / 10, r / 10
        )


@torch.no_grad()
def joint_plan(model, state, horizon):
    candidates = 64
    mean = torch.zeros(horizon, 2, 1, device=state.device)
    std = torch.ones_like(mean) * 1.5
    for _ in range(3):
        plans = (
            mean + std * torch.randn(candidates, horizon, 2, 1, device=state.device)
        ).clamp(-2, 2)
        predicted = state[None].expand(candidates, -1, -1).clone()
        scores = torch.zeros(candidates, device=state.device)
        for t in range(horizon):
            predicted, reward = model(predicted, plans[:, t])
            scores += (0.99**t) * reward
        elite = plans[scores.topk(8).indices]
        mean = elite.mean(0)
        std = elite.std(0).clamp_min(0.05)
    return mean[0]


def main():
    args = args_for("Joint multi-agent world model")
    device = torch.device(args.device)
    if args.smoke:
        s = torch.randn(8, 2, 3)
        a = torch.randn(8, 2, 1)
        model = JointWorld(torch.zeros(3), torch.ones(3), torch.zeros(3), torch.ones(3))
        check_loss(
            model.loss(s, a, s + 0.1 * torch.randn_like(s), torch.randn(8)), model
        )
        model.eval()
        with torch.no_grad():
            p, r = model(s, a)
            pp, rr = model(s.flip(1), a.flip(1))
            assert torch.allclose(pp, p.flip(1), atol=1e-5) and torch.allclose(
                r, rr, atol=1e-5
            )
        return
    rows = collect(args.episodes, args.seed)
    n = len(rows)
    train = flatten(rows[: int(0.7 * n)], device)
    val = flatten(rows[int(0.7 * n) : int(0.85 * n)], device)
    test = flatten(rows[int(0.85 * n) :], device)
    s, a, ns, r = train
    delta = ns - s
    model = JointWorld(
        s.mean((0, 1)),
        s.std((0, 1)).clamp_min(1e-4),
        delta.mean((0, 1)),
        delta.std((0, 1)).clamp_min(1e-4),
        args.variant != "independent",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    log = start_log(58, args)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for _ in range(40):
            idx = torch.randint(len(s), (256,), device=device)
            loss = model.loss(*[x[idx] for x in train])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            v = model.loss(*val).item()
        log.log({"train/joint_loss": loss.item(), "val/joint_loss": v}, step=epoch)
        if v < best:
            best = v
            torch.save(model.state_dict(), "joint_world.pth")
    model.load_state_dict(
        torch.load("joint_world.pth", map_location=device, weights_only=True)
    )
    model.eval()
    with torch.no_grad():
        pred, reward = model(*test[:2])
        mse = float((pred - test[2]).square().mean())
        rmse = float((reward - test[3]).square().mean().sqrt())
    env = TeamPendulum(0)
    returns = []
    for seed in range(2000, 2003):
        obs = env.reset(seed)
        total = 0.0
        while True:
            action = joint_plan(model, torch.tensor(obs, device=device), args.horizon)
            obs, r, done = env.step(action.cpu().numpy())
            total += r
            if done:
                break
        returns.append(total)
    env.close()
    metrics = {
        "test_state_mse": mse,
        "test_reward_rmse": rmse,
        "test_team_return": float(np.mean(returns)),
        "returns": returns,
    }
    save_metrics(metrics)
    print(metrics)
    log.log(
        {
            "test/state_mse": mse,
            "test/reward_rmse": rmse,
            "test/team_return": metrics["test_team_return"],
        },
        step=args.epochs + 1,
    )
    log.finish()


if __name__ == "__main__":
    main()
```

## 58.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

本章奖励同时包含当前环境转移回报和下一状态角差惩罚，这是明确的自定义团队目标。若研究真实物理相互作用，需换成有相互作用的环境；增加 attention 本身不会生成训练数据里不存在的相互作用。

## 58.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 58.7 对照实验：每次只改变一个因素

- **独立预测基线：** 使用 `--variant independent` 禁用跨智能体 attention，但保持共享 token 编码和团队奖励头。比较状态预测与奖励预测，确认哪个任务真正需要交互信息。
- **排列一致性：** smoke 已检查交换两个 agent 后状态输出对应交换、团队奖励不变。若加入角色 ID，必须把 ID 一起交换，否则原对称性假设不再成立。
- **团队耦合强度：** 将 reward 中 `.5*difference**2` 改成 0 或 2，重新采集并训练。更强的奖励耦合会改变规划目标，不能继续与旧奖励定义的回报直接对比。

## 58.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 58.9 原始论文与官方资料

- [QMIX：联合价值与执行约束](https://arxiv.org/abs/1803.11485)
- [MAPPO 官方基准](https://github.com/marlbenchmark/on-policy)
- [多智能体基准工具官方仓库](https://github.com/facebookresearch/BenchMARL)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
