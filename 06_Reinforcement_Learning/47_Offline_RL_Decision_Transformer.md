# 第 47 章　离线强化学习与 Decision Transformer

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 47.1 本章要解决什么问题

这一章先收集一份固定 CartPole 轨迹集，再关闭采集环境。随后训练只读这份数据，比较行为克隆 BC 与带 return-to-go 条件的 Decision Transformer。评估环境只计算成绩，绝不把评估轨迹写回训练集。

数据来自手写反馈规则和随机动作的混合，不冒充专家数据。DT 的主实验使用因果 Transformer，按 return、state、action 三种 token 排列；它是离散动作的小规模实现，不复现 D4RL/Atari 全部设置。关键应用问题是：同样的离线数据，给定期望回报能否改变学到的行为？

## 47.2 先看数据与必要原理

### 离线数据的限制

离线 RL 没有机会在训练中任意询问环境。对数据里很少出现的动作，价值模型可能外推得过高；行为克隆只能模仿数据中的动作。DT 用监督学习拟合 \(p(a_t\mid R_t,s_t,a_{<t},s_{<t})\)，其中 \(R_t=\sum_{k=t}^{T-1}r_k\)。它不因为叫 Transformer 就自动获得超出数据覆盖的行动能力。

本章每个时间步生成三个 token：`R_t,s_t,a_t`。在 `s_t` 所在位置预测 `a_t`，严格的上三角因果 mask 避免读到当前动作。把输出错误地取自 `a_t` 位置，会形成标签泄漏，训练精度很好但部署失败。

输入尺寸是 states `[B,T,4]`、actions `[B,T]`、RTG `[B,T,1]`，token 序列 `[B,3T,64]`。时间嵌入表示原始 episode 的绝对时刻，不能把每次截取的窗口都重置为 0。训练/验证按整条 episode 划分。验证交叉熵选择模型；最终真实回报使用独立种子。

## 47.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch47
cd /root/CxW/dl_ch47
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 47.4 完整代码：按顺序保存文件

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


def collect(count, seed):
    env = make_env("CartPole-v1", seed)
    episodes = []
    for ep in range(count):
        obs, _ = env.reset(seed=seed + ep)
        states = []
        actions = []
        rewards = []
        noise = np.random.uniform(0.05, 0.7)
        while True:
            action = int(obs[2] + 0.2 * obs[3] > 0)
            if np.random.random() < noise:
                action = env.action_space.sample()
            states.append(obs.copy())
            actions.append(action)
            obs, r, term, trunc, _ = env.step(action)
            rewards.append(r)
            if term or trunc:
                break
        rtg = np.cumsum(np.asarray(rewards, np.float32)[::-1])[::-1].copy() / 500
        episodes.append(
            (np.asarray(states, np.float32), np.asarray(actions, np.int64), rtg)
        )
    env.close()
    return episodes


def batch(episodes, device, size=32, length=8):
    eligible = [e for e in episodes if len(e[1]) >= length]
    assert eligible, "need longer trajectories for the selected context"
    s, a, r, t = [], [], [], []
    for _ in range(size):
        state, action, rtg = random.choice(eligible)
        start = random.randrange(len(action) - length + 1)
        s.append(state[start : start + length])
        a.append(action[start : start + length])
        r.append(rtg[start : start + length, None])
        t.append(np.arange(start, start + length))
    return [torch.tensor(np.asarray(x), device=device) for x in (s, a, r, t)]


class DecisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Linear(4, 64)
        self.action = nn.Embedding(2, 64)
        self.rtg = nn.Linear(1, 64)
        self.time = nn.Embedding(501, 64)
        layer = nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0.1, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(64, 2)

    def forward(self, s, a, r, t):
        temporal = self.time(t)
        tokens = torch.stack(
            [
                self.rtg(r) + temporal,
                self.state(s) + temporal,
                self.action(a) + temporal,
            ],
            2,
        ).flatten(1, 2)
        length = tokens.size(1)
        mask = torch.ones(length, length, device=s.device, dtype=torch.bool).triu(1)
        hidden = self.transformer(tokens, mask=mask)
        return self.head(hidden[:, 1::3])


@torch.no_grad()
def assess(model, variant, device, desired, seeds):
    model.eval()
    env = make_env("CartPole-v1", 0)
    returns = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        states = []
        actions = []
        rtg = []
        total = 0.0
        while True:
            states.append(obs.copy())
            rtg.append((desired - total) / 500)
            actions.append(0)
            s = torch.tensor(np.asarray(states[-8:]), device=device)[None]
            if variant == "bc":
                logits = model(s)
            else:
                a = torch.tensor(actions[-8:], device=device)[None]
                r = torch.tensor(rtg[-8:], device=device, dtype=torch.float32)[
                    None, :, None
                ]
                t = torch.arange(len(states) - s.size(1), len(states), device=device)[
                    None
                ]
                logits = model(s, a, r, t)
            action = int(logits[0, -1].argmax())
            actions[-1] = action
            obs, reward, term, trunc, _ = env.step(action)
            total += reward
            if term or trunc:
                break
        returns.append(total)
    env.close()
    return returns


def main():
    args = args_for("Offline BC and Decision Transformer")
    variant = "dt" if args.variant == "default" else args.variant
    assert variant in ("dt", "bc")
    device = torch.device(args.device)
    model = (DecisionTransformer() if variant == "dt" else mlp(4, 2, 64)).to(device)
    if args.smoke:
        s = torch.randn(4, 8, 4)
        a = torch.randint(2, (4, 8))
        r = torch.randn(4, 8, 1)
        t = torch.arange(8)[None].expand(4, -1)
        logits = model(s, a, r, t) if variant == "dt" else model(s)
        check_loss(F.cross_entropy(logits.flatten(0, 1), a.flatten()), model)
        model.eval()
        if variant == "dt":
            with torch.no_grad():
                first = model(s, a, r, t)[:, 0]
                changed = a.clone()
                changed[:, 0] = 1 - changed[:, 0]
                assert torch.allclose(first, model(s, changed, r, t)[:, 0], atol=1e-6)
        return
    episodes = collect(args.episodes, args.seed)
    split = int(len(episodes) * 0.8)
    train, val = episodes[:split], episodes[split:]
    assert len(val) > 0
    desired = float(np.quantile([500 * e[2][0] for e in train], 0.9))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    log = start_log(47, args)
    best = float("inf")
    fixed_state = random.getstate()
    random.seed(900)
    validation = batch(val, device, size=128)
    random.setstate(fixed_state)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _ in range(50):
            s, a, r, t = batch(train, device)
            logits = model(s, a, r, t) if variant == "dt" else model(s)
            loss = F.cross_entropy(logits.flatten(0, 1), a.flatten())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            s, a, r, t = validation
            logits = model(s, a, r, t) if variant == "dt" else model(s)
            validation_loss = F.cross_entropy(logits.flatten(0, 1), a.flatten()).item()
        log.log(
            {
                "train/action_ce": float(np.mean(losses)),
                "val/action_ce": validation_loss,
            },
            step=epoch,
        )
        if validation_loss < best:
            best = validation_loss
            torch.save(model.state_dict(), "best.pth")
    model.load_state_dict(
        torch.load("best.pth", map_location=device, weights_only=True)
    )
    returns = assess(model, variant, device, desired, range(2000, 2020))
    metrics = {
        "test_return_mean": float(np.mean(returns)),
        "returns": returns,
        "desired_return": desired,
        "validation_ce": best,
        "dataset_steps": sum(len(e[1]) for e in episodes),
    }
    save_metrics(metrics)
    print(metrics)
    log.log({"test/return_mean": metrics["test_return_mean"]}, step=args.epochs + 1)
    log.finish()


if __name__ == "__main__":
    main()
```

## 47.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

`--episodes 120 --epochs 60` 可以增加离线数据和训练预算。smoke 额外检查改变当前动作 token 不影响当前位置预测，以排除最常见的因果 mask 泄漏。验证集合也只用于离线动作损失；在线最终成绩不反向写入数据。

## 47.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 47.7 对照实验：每次只改变一个因素

- **BC 对照：** 使用 `--variant bc`。BC 只读取当前状态，因此比较的是完整决策方式，不是同参数量网络；报告这一差异。
- **期望回报：** 固定已经训练的模型，在 `assess` 中把 desired 调成训练轨迹回报的 50%、90% 分位与训练最大值。超出数据最大值的目标只能视为外推测试，不能预设会更强。
- **数据质量：** 调整采集噪声区间为 `.5,1.0`，把训练数据改成低质量数据。保持 episode 数并同时报告总转移数，比较条件模型是否仍有可模仿的高回报行为。

## 47.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 47.9 原始论文与官方资料

- [Decision Transformer 原论文](https://arxiv.org/abs/2106.01345)
- [Decision Transformer 官方代码](https://github.com/kzl/decision-transformer)
- [CQL 原论文：离线外推问题](https://arxiv.org/abs/2006.04779)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
