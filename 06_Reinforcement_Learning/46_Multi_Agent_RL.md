# 第 46 章　多智能体强化学习：CTDE、MAPPO 与 QMIX

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 46.1 本章要解决什么问题

本章构造两个 CartPole 的合作包装环境：两个智能体各自只看自己的四维观测，只有当两根杆都持续平衡时团队才能继续得分，任何一个任务真正失败就结束团队 episode。它是明确构造的教学合作任务，不是 SMAC、MPE 或标准多智能体基准。

主实验支持 MAPPO 风格的集中价值 PPO 与 QMIX 单调混合。它们共享局部策略/局部 Q 网络，但加入智能体 one-hot 标识。训练可读取两个观测拼成的全局状态；执行动作时，每个智能体仍只读取本地观测和自己的标识。完整实现涵盖合作数据采集、训练、独立评估和检查点。

## 46.2 先看数据与必要原理

### CTDE 为什么要区分两种输入

局部观测 `obs` 是 `[B,2,4]`，拼上智能体 ID 后 `[B,2,6]`；全局状态为 `[B,8]`。MAPPO Critic 输出一个团队价值，Actor 输出 `[B,2,2]` 的动作 logits。团队优势可以给每个智能体各自的 PPO 比率使用。

QMIX 先计算每个智能体选中动作的局部值 \(q_1,q_2\)，再以状态条件超网络产生非负混合权重。这样保证 \(\partial Q_{tot}/\partial q_i\ge0\)，局部 argmax 可以与单调混合后的联合最大化一致。

\[
Q_{tot}=W_2(s)\operatorname{ELU}(W_1(s)[q_1,q_2]^T+b_1(s))+b_2(s),\quad W_1,W_2\ge0.
\]

非负性通过 `abs()` 保证，ELU 的导数非负。这个限制让分散执行更容易，也限制了能表达的联合价值函数。MAPPO 与 QMIX 不是同一个算法换 loss：一个使用新策略轨迹，另一个使用回放和目标网络。

## 46.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch46
cd /root/CxW/dl_ch46
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 46.4 完整代码：按顺序保存文件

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
from torch.distributions import Categorical
from common import args_for, mlp, start_log, save_metrics, check_loss, make_env, Replay


class TeamEnv:
    def __init__(self, seed):
        self.envs = [make_env("CartPole-v1", seed + i) for i in range(2)]

    def reset(self, seed):
        return np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(self.envs)])

    def step(self, actions):
        rows = [e.step(int(a)) for e, a in zip(self.envs, actions)]
        obs = np.stack([r[0] for r in rows])
        terminated = any(r[2] for r in rows)
        truncated = any(r[3] for r in rows)
        return obs, float(min(r[1] for r in rows)), terminated, truncated

    def close(self):
        for env in self.envs:
            env.close()


def local_input(obs):
    ids = torch.eye(2, device=obs.device).expand(obs.size(0), -1, -1)
    return torch.cat([obs, ids], -1)


class Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(8, 2 * 32)
        self.b1 = nn.Linear(8, 32)
        self.w2 = nn.Linear(8, 32)
        self.b2 = mlp(8, 1, 32)

    def forward(self, q, state):
        w1 = self.w1(state).abs().view(-1, 2, 32)
        hidden = F.elu(torch.bmm(q[:, None, :], w1).squeeze(1) + self.b1(state))
        return (hidden * self.w2(state).abs()).sum(-1) + self.b2(state).squeeze(-1)


@torch.no_grad()
def score(local, device, seeds):
    env = TeamEnv(0)
    returns = []
    for seed in seeds:
        obs = env.reset(seed)
        total = 0.0
        while True:
            x = torch.tensor(obs, device=device)[None]
            action = local(local_input(x))[0].argmax(-1).cpu().numpy()
            obs, r, term, trunc = env.step(action)
            total += r
            if term or trunc:
                break
        returns.append(total)
    env.close()
    return float(np.mean(returns)), returns


def main():
    args = args_for("CTDE MAPPO and QMIX teaching environment")
    variant = "mappo" if args.variant == "default" else args.variant
    assert variant in ("mappo", "qmix")
    device = torch.device(args.device)
    local = mlp(6, 2, 64).to(device)
    value = mlp(8, 1, 64).to(device)
    mixer = Mixer().to(device)
    if args.smoke:
        obs = torch.randn(5, 2, 4)
        q = local(local_input(obs)).max(-1).values
        joint = mixer(q, obs.flatten(1))
        derivative = torch.autograd.grad(joint.sum(), q, retain_graph=True)[0]
        assert (derivative >= 0).all()
        check_loss(joint.square().mean(), local)
        return
    log = start_log(46, args)
    env = TeamEnv(args.seed)
    obs = env.reset(args.seed)
    steps = 0
    episode = 0
    best = -1.0
    params = list(local.parameters()) + list(
        value.parameters() if variant == "mappo" else mixer.parameters()
    )
    optimizer = torch.optim.Adam(params, lr=3e-4)
    target_local = copy.deepcopy(local)
    target_mixer = copy.deepcopy(mixer)
    replay = Replay()
    while steps < args.steps:
        rows = []
        for _ in range(min(256, args.steps - steps)):
            x = torch.tensor(obs, device=device)[None]
            with torch.no_grad():
                logits = local(local_input(x))
                dist = Categorical(logits=logits)
                if variant == "mappo":
                    action = dist.sample()[0]
                else:
                    action = logits[0].argmax(-1)
                    epsilon = max(0.05, 1 - steps / (args.steps * 0.6))
                    choose = torch.rand(2, device=device) < epsilon
                    action = torch.where(
                        choose, torch.randint(2, (2,), device=device), action
                    )
                v = value(x.flatten(1)).item()
                old = dist.log_prob(action[None])[0].cpu().numpy()
            nxt, r, term, trunc = env.step(action.cpu().numpy())
            with torch.no_grad():
                nv = value(torch.tensor(nxt, device=device).flatten()[None]).item()
            rows.append(
                (obs.copy(), action.cpu().numpy(), r, term, term or trunc, v, nv, old)
            )
            replay.add(obs, action.cpu().numpy(), r, nxt, term)
            obs = nxt
            steps += 1
            if term or trunc:
                episode += 1
                obs = env.reset(args.seed + 100 * episode)
        if variant == "mappo":
            ss, aa, rr, tt, ee, vv, nv, old = zip(*rows)
            adv = np.zeros(len(rows), np.float32)
            last = 0.0
            for i in reversed(range(len(rows))):
                last = (
                    rr[i]
                    + 0.99 * (1 - tt[i]) * nv[i]
                    - vv[i]
                    + 0.99 * 0.95 * (1 - ee[i]) * last
                )
                adv[i] = last
            ret = torch.tensor(adv + np.asarray(vv, np.float32), device=device)
            adv = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8), device=device)[
                :, None
            ]
            s = torch.tensor(np.array(ss), device=device)
            a = torch.tensor(np.array(aa), device=device)
            old = torch.tensor(np.array(old), device=device)
            for _ in range(4):
                dist = Categorical(logits=local(local_input(s)))
                ratio = (dist.log_prob(a) - old).exp()
                policy = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                v = value(s.flatten(1)).squeeze(-1)
                loss = (
                    policy
                    + 0.5 * (v - ret).square().mean()
                    - 0.01 * dist.entropy().mean()
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 0.5)
                optimizer.step()
        elif len(replay.data) >= 128:
            for _ in range(len(rows)):
                s, a, r, ns, t = replay.sample(128, device)
                chosen = (
                    local(local_input(s)).gather(-1, a.long()[..., None]).squeeze(-1)
                )
                prediction = mixer(chosen, s.flatten(1))
                with torch.no_grad():
                    actions = local(local_input(ns)).argmax(-1, keepdim=True)
                    nextq = (
                        target_local(local_input(ns)).gather(-1, actions).squeeze(-1)
                    )
                    target = r + 0.99 * (1 - t) * target_mixer(nextq, ns.flatten(1))
                loss = F.smooth_l1_loss(prediction, target)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 10.0)
                optimizer.step()
            if steps // 2000 != (steps - len(rows)) // 2000:
                target_local.load_state_dict(local.state_dict())
                target_mixer.load_state_dict(mixer.state_dict())
        if steps // 2000 != (steps - len(rows)) // 2000 or steps == args.steps:
            val, _ = score(local, device, range(10000, 10005))
            print(steps, val)
            log.log({"val/team_return": val}, step=steps)
            if val > best:
                best = val
                torch.save(local.state_dict(), "best_local.pth")
    local.load_state_dict(
        torch.load("best_local.pth", map_location=device, weights_only=True)
    )
    test, returns = score(local, device, range(20000, 20020))
    save_metrics({"test_team_return": test, "returns": returns})
    log.log({"test/team_return": test}, step=steps + 1)
    log.finish()
    env.close()


if __name__ == "__main__":
    main()
```

## 46.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

该包装环境的两套物理过程没有相互施力，耦合仅来自团队回报与共同结束条件。因此它适合检查 CTDE 张量和训练逻辑，不能作为现实协作能力的证据。迁移到 MPE 或 SMAC 时必须重写环境适配、可行动作 mask 和 agent 存活 mask。

## 46.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 46.7 对照实验：每次只改变一个因素

- **算法对照：** 运行默认 MAPPO 和 `--variant qmix`。相同真实团队步数下，QMIX 执行了更多梯度更新，因此除了样本效率还应记录训练时间；不能只比较 epoch 数。
- **集中价值的作用：** 把 Critic 的全局输入改为单个局部观测，需要同步把输入维度改为 4，再保持其他设置对照。这相当于牺牲全局信息的基线。
- **单调约束：** 在单独副本取消 Mixer 的 `abs()`，运行 smoke 中的单调性检查。它可能不再通过；即使训练 loss 下降，也不能继续声称局部贪心保证联合最优。

## 46.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 46.9 原始论文与官方资料

- [MAPPO 原论文](https://arxiv.org/abs/2103.01955)
- [MAPPO 官方代码](https://github.com/marlbenchmark/on-policy)
- [QMIX 原论文](https://arxiv.org/abs/1803.11485)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
