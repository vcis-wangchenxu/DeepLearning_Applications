# 第 57 章　JEPA 与 V-JEPA：预测表征而不是重建像素

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 57.1 本章要解决什么问题

本章采集 Pendulum 的真实渲染帧，训练一个动作条件时序 JEPA：观察一段历史图像，预测后续帧的目标表征。目标编码器由在线编码器的指数移动平均更新，后续像素不进入预测器。

主实验是真实图像序列上的卷积编码器 + GRU 预测器，使用时间块遮蔽。它用于验证 JEPA 的 stop-gradient、EMA 和潜表征预测机制，不是 V-JEPA 的视频 ViT、时空块 mask 或大规模视频预训练复现。最后用冻结编码器上的角度线性探针检验表征是否保留可用信息。

## 57.2 先看数据与必要原理

### 哪一条路径可以看未来

上下文编码器只能把可见历史提供给 predictor；目标编码器可以读取训练时的未来帧，产生停止梯度的监督目标。未来帧只是标签来源，不是预测器输入。

\[
L_{pred}=\|\operatorname{normalize}(p_\phi(z_{context},a))-
\operatorname{sg}(\operatorname{normalize}(f_{EMA}(x_{future})))\|^2.
\]

EMA 更新 \(\theta_{EMA}\leftarrow .99\theta_{EMA}+.01\theta\)。所有输入来自常量表示时预测损失也可能很小，因此本教学实现额外加入在线特征标准差惩罚，作为防坍塌诊断和约束；这不是声称原始 V-JEPA 使用同一个显式项。

视频张量是 `[B,T,3,32,32]`，帧表征 `[B,T,64]`，预测器输出未来的 64 维向量。本模型没有像素解码器，不能把预测向量画成“生成的视频”。线性探针只用训练分区的角度标签拟合，在独立测试轨迹评估，不把标签反馈到 JEPA 编码器。

## 57.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch57
cd /root/CxW/dl_ch57
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'gymnasium==1.0.0' 'swanlab==0.10.6'
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

经典环境产生的交互轨迹就是本章的数据集，无须下载图像数据。代码只在正式运行时导入 Gymnasium；离线检查不启动环境。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 57.4 完整代码：按顺序保存文件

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
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import copy
import random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import args_for, start_log, save_metrics, check_loss


def collect_video(episodes, seed):
    import gymnasium as gym
    from PIL import Image

    env = gym.make("Pendulum-v1", render_mode="rgb_array")
    env.action_space.seed(seed)
    data = []

    def frame():
        return np.asarray(Image.fromarray(env.render()).resize((32, 32))).copy()

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        frames = [frame()]
        states = [obs.copy()]
        actions = []
        while True:
            a = env.action_space.sample()
            obs, r, term, trunc, _ = env.step(a)
            frames.append(frame())
            states.append(obs.copy())
            actions.append(a.copy())
            if term or trunc:
                break
        data.append(
            (
                np.asarray(frames),
                np.asarray(actions, np.float32),
                np.asarray(states, np.float32),
            )
        )
    env.close()
    return data


def windows(data, device, batch=16, length=12):
    frames = []
    actions = []
    for _ in range(batch):
        f, a, s = random.choice(data)
        start = random.randrange(len(a) - length + 1)
        frames.append(f[start : start + length + 1])
        actions.append(a[start : start + length])
    x = (
        torch.tensor(np.asarray(frames), device=device).permute(0, 1, 4, 2, 3).float()
        / 255
    )
    a = torch.tensor(np.asarray(actions), device=device)
    return x, a


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 64),
        )

    def forward(self, x):
        return self.net(x)


class TemporalJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.online = Encoder()
        self.target = copy.deepcopy(self.online).requires_grad_(False)
        self.gru = nn.GRUCell(65, 64)
        self.predictor = nn.Linear(64, 64)

    def loss(self, frames, actions, context=6):
        b, t = frames.shape[:2]
        z = self.online(frames.flatten(0, 1)).reshape(b, t, 64)
        with torch.no_grad():
            target = self.target(frames.flatten(0, 1)).reshape(b, t, 64)
        h = torch.zeros(b, 64, device=frames.device)
        for k in range(context - 1):
            h = self.gru(torch.cat([z[:, k], actions[:, k] / 2], -1), h)
        predicted = z[:, context - 1]
        loss = 0.0
        for k in range(context - 1, t - 1):
            h = self.gru(torch.cat([predicted, actions[:, k] / 2], -1), h)
            predicted = self.predictor(h)
            loss = loss + F.mse_loss(
                F.normalize(predicted, dim=-1), F.normalize(target[:, k + 1], dim=-1)
            )
        prediction_loss = loss / (t - context)
        std = (z.flatten(0, 1).var(0, unbiased=False) + 1e-4).sqrt()
        variance_loss = F.relu(1 - std).mean()
        return prediction_loss + 0.05 * variance_loss, prediction_loss, std.mean()

    @torch.no_grad()
    def update_target(self):
        for p, q in zip(self.online.parameters(), self.target.parameters()):
            q.lerp_(p, 0.01)


@torch.no_grad()
def embeddings(encoder, data, device):
    frames = np.concatenate([row[0] for row in data])
    states = np.concatenate([row[2] for row in data])
    features = []
    for start in range(0, len(frames), 256):
        x = (
            torch.tensor(frames[start : start + 256], device=device)
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        features.append(encoder(x))
    return torch.cat(features), torch.tensor(states[:, :2], device=device)


def main():
    args = args_for("Action-conditioned temporal JEPA")
    device = torch.device(args.device)
    model = TemporalJEPA().to(device)
    if args.smoke:
        frames = torch.rand(4, 9, 3, 32, 32)
        actions = torch.randn(4, 8, 1)
        loss, _, _ = model.loss(frames, actions, context=4)
        check_loss(loss, model)
        assert all(p.grad is None for p in model.target.parameters())
        return
    data = collect_video(args.episodes, args.seed)
    n = len(data)
    train, val, test = (
        data[: int(0.7 * n)],
        data[int(0.7 * n) : int(0.85 * n)],
        data[int(0.85 * n) :],
    )
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=3e-4
    )
    validation = windows(val, device, batch=32)
    log = start_log(57, args)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for _ in range(30):
            loss, pred, std = model.loss(*windows(train, device))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            model.update_target()
        model.eval()
        with torch.no_grad():
            v, _, _ = model.loss(*validation)
        log.log(
            {
                "train/prediction_loss": float(pred.detach()),
                "train/feature_std": float(std.detach()),
                "val/total_loss": float(v),
            },
            step=epoch,
        )
        if float(v) < best:
            best = float(v)
            torch.save(model.state_dict(), "jepa.pth")
    model.load_state_dict(
        torch.load("jepa.pth", map_location=device, weights_only=True)
    )
    model.eval()
    tx, ty = embeddings(model.online, train, device)
    vx, vy = embeddings(model.online, val, device)
    qx, qy = embeddings(model.online, test, device)
    probe = nn.Linear(64, 2).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3)
    best_probe = float("inf")
    for step in range(500):
        idx = torch.randint(len(tx), (256,), device=device)
        loss = F.mse_loss(probe(tx[idx]), ty[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            with torch.no_grad():
                v = F.mse_loss(probe(vx), vy).item()
            if v < best_probe:
                best_probe = v
                torch.save(probe.state_dict(), "probe.pth")
    probe.load_state_dict(
        torch.load("probe.pth", map_location=device, weights_only=True)
    )
    with torch.no_grad():
        mse = F.mse_loss(probe(qx), qy).item()
        constant = F.mse_loss(ty.mean(0).expand_as(qy), qy).item()
        test_loss, _, test_std = model.loss(*windows(test, device, batch=32))
    metrics = {
        "test_probe_mse": mse,
        "constant_baseline_mse": constant,
        "test_prediction_total": float(test_loss),
        "test_feature_std": float(test_std),
    }
    save_metrics(metrics)
    print(metrics)
    log.log(
        {
            "test/probe_mse": mse,
            "test/constant_baseline": constant,
            "examples/real_frame": log.Image(
                test[0][0][-1], caption="真实环境帧，不是模型生成帧"
            ),
        },
        step=args.epochs + 1,
    )
    log.finish()


if __name__ == "__main__":
    main()
```

## 57.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

本章正式采集图像需要渲染依赖，先运行 `python -m pip install "gymnasium[classic-control]==1.0.0" pillow`。无桌面的节点可先设置 `export SDL_VIDEODRIVER=dummy`。smoke 不导入渲染组件，因此可先独立确认模型计算。

## 57.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 57.7 对照实验：每次只改变一个因素

- **动作条件：** 把传入 predictor 的动作全部置零，保持数据不变，比较预测和探针结果。如果任务需要区分不同扭矩，删除动作会增加未来的不确定性。
- **EMA 动量：** 将 `.01` 更新比例改为 `.001` 或 `.1`，同时观察预测误差和特征标准差。预测误差低但特征方差接近零不能视为成功。
- **遮挡未来长度：** 调整 context 与 length，保持训练帧数预算相同，比较较短上下文、较长未来预测是否损害可用表征。探针必须重新拟合，不能拿旧探针测新编码器。

## 57.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 57.9 原始论文与官方资料

- [V-JEPA 官方仓库](https://github.com/facebookresearch/jepa)
- [I-JEPA 原论文](https://arxiv.org/abs/2301.08243)
- [V-JEPA 作者论文](https://arxiv.org/abs/2404.08471)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
