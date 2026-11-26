# 第 59 章　社会经济与产业世界模型：从可检验的时间序列模型开始

> 学习方式：先理解输入、输出和评价标准，再复制代码运行。每章是独立项目；本文的 `common.py` 也需要在本章重新创建。本文是按课程目标编写的实验教程，教学规模与论文基准设置的差异会明确说明。

## 59.1 本章要解决什么问题

本章使用 statsmodels 公开的美国宏观经济季度数据，建立多变量概率预测基线。数据覆盖 1959Q1–2009Q3，共 203 条原始季度记录；它适合学习时间切分、趋势变换、概率预测和情景敏感性，不是当前经济状况数据。

主实验是完整可训练的 GRU 多步预测器：读取真实 CSV，构造增长率和水平变量，只在历史训练区间拟合标准化参数，在后续时间区间验证与测试，并输出情景预测表。它没有把政策动作建成可干预机制，因此属于经济世界模型的被动预测基线，不能直接用于识别政策因果效应或替代产业机制模型。

## 59.2 先看数据与必要原理

### 先定义变量与预测问题

选取 realgdp、realcons、realinv、unemp、infl、tbilrate。前三个正值总量转成季度对数增长百分比 `100*diff(log(x))`，后三个保留原始率值。这样避免网络只追踪长期规模趋势。该变换减少一行数据，剩余 202 个时点。

输入过去 12 个季度 `[B,12,6]`，一次输出未来 4 个季度每个变量的均值和 log-variance `[B,4,6]`。这是直接多步预测，不逐步把自身预测回喂。模型以对角高斯 NLL 训练，忽略同一时刻变量之间残差相关性；预测区间因此只是边际区间。

按时间先后 70%/15%/15% 划分。验证/测试的输入可以包含预测起点之前已经观测到的历史，但预测目标必须完整落在相应区间。标准化只拟合训练时段，测试期间不重新估计。重叠预测窗口彼此相关，所以不能把每个窗口当成独立实验样本随意做显著性检验。

“把最近一期失业率提高一个百分点”在本章仅改变模型输入，得到条件预测差异。该操作没有识别外生政策、混杂因素或结构方程，不能写成“某政策使 GDP 改变多少”。将来迁移到稀土产业，需要另建库存、产能、价格、订单、贸易、技术约束及行动变量，并验证时滞和数据口径。

## 59.3 准备独立项目

在 SCNet 终端中执行：

```bash
mkdir -p /root/CxW/dl_ch59
cd /root/CxW/dl_ch59
```

沿用平台现有的 Python 3.11、PyTorch 2.7.1，不替换平台提供的加速卡适配版本。需要新装的环境依赖可执行：

```bash
python -m pip install 'swanlab==0.10.6' matplotlib
swanlab login
```

若这些依赖已经安装，直接继续。这里不用 `torchvision`，默认不创建可视化窗口，远程 Notebook 可以直接运行。`--device cuda:0` 使用 SCNet 已适配的 PyTorch 设备接口；无卡验证可以使用 `--device cpu`。SwanLab 的动态硬件探针在初始化前关闭，以避开已有的显存范围报错，训练指标仍会上传。

本章使用公开宏观经济季度数据。下载、时间顺序切分和训练集标准化均在本章代码中完成。

本章在当前目录保存检查点和 `metrics.json`。同一目录再次运行会覆盖同名结果；做对照实验时创建不同的子目录，并把本章两个文件一起复制过去，或在运行后把结果重命名。不要在同一目录并行运行两个训练任务。

## 59.4 完整代码：按顺序保存文件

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
import csv
import urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import args_for, start_log, save_metrics, check_loss


NAMES = [
    "gdp_growth",
    "consumption_growth",
    "investment_growth",
    "unemployment",
    "inflation",
    "bill_rate",
]
URL = "https://raw.githubusercontent.com/statsmodels/statsmodels/main/statsmodels/datasets/macrodata/macrodata.csv"


def load_data():
    path = Path("macrodata.csv")
    if not path.exists():
        urllib.request.urlretrieve(URL, path)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    columns = ["realgdp", "realcons", "realinv", "unemp", "infl", "tbilrate"]
    raw = np.asarray([[float(row[c]) for c in columns] for row in rows], np.float64)
    assert np.isfinite(raw).all() and (raw[:, :3] > 0).all()
    growth = 100 * np.diff(np.log(raw[:, :3]), axis=0)
    data = np.concatenate([growth, raw[1:, 3:]], axis=1).astype(np.float32)
    return data


def windows(data, start, end, device, context=12, horizon=4):
    origins = range(max(start, context), end - horizon + 1)
    x = np.asarray([data[t - context : t] for t in origins])
    y = np.asarray([data[t : t + horizon] for t in origins])
    assert len(x) > 0
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


class Forecaster(nn.Module):
    def __init__(self, horizon=4):
        super().__init__()
        self.horizon = horizon
        self.gru = nn.GRU(6, 48, batch_first=True)
        self.head = nn.Linear(48, horizon * 12)

    def forward(self, x):
        _, h = self.gru(x)
        out = self.head(h[-1]).reshape(-1, self.horizon, 12)
        mean, logvar = out.chunk(2, -1)
        return mean, logvar.clamp(-6, 3)


def nll(model, x, y):
    mean, lv = model(x)
    return 0.5 * ((mean - y).square() * (-lv).exp() + lv + np.log(2 * np.pi)).mean()


def main():
    args = args_for("Macroeconomic probabilistic forecasting")
    device = torch.device(args.device)
    model = Forecaster().to(device)
    if args.smoke:
        x = torch.randn(8, 12, 6)
        y = torch.randn(8, 4, 6)
        check_loss(nll(model, x, y), model)
        assert model(x)[0].shape == (8, 4, 6)
        return
    data = load_data()
    a = int(len(data) * 0.7)
    b = int(len(data) * 0.85)
    mean = data[:a].mean(0)
    std = data[:a].std(0).clip(1e-4)
    normalized = (data - mean) / std
    tx, ty = windows(normalized, 0, a, device)
    vx, vy = windows(normalized, a, b, device)
    qx, qy = windows(normalized, b, len(data), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    log = start_log(59, args)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tx), device=device)
        for idx in order.split(32):
            loss = nll(model, tx[idx], ty[idx])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            v = nll(model, vx, vy).item()
        log.log({"train/nll": loss.item(), "val/nll": v}, step=epoch)
        if v < best:
            best = v
            torch.save(model.state_dict(), "forecast.pth")
    model.load_state_dict(
        torch.load("forecast.pth", map_location=device, weights_only=True)
    )
    model.eval()
    with torch.no_grad():
        prediction, lv = model(qx)
    pred = prediction.cpu().numpy() * std + mean
    truth = qy.cpu().numpy() * std + mean
    sigma = np.exp(0.5 * lv.cpu().numpy()) * std
    baseline = (
        np.repeat(
            qx[
                :,
                -1:,
            ]
            .cpu()
            .numpy(),
            4,
            axis=1,
        )
        * std
        + mean
    )
    mae = np.abs(pred - truth).mean((0, 1))
    naive_mae = np.abs(baseline - truth).mean((0, 1))
    coverage = (np.abs(pred - truth) <= 1.645 * sigma).mean((0, 1))
    metrics = {
        "variables": NAMES,
        "test_mae": mae.tolist(),
        "persistence_mae": naive_mae.tolist(),
        "marginal_90_coverage": coverage.tolist(),
        "train_end_index": a,
        "val_end_index": b,
        "test_origins": len(qx),
        "source_last_quarter": "2009Q3",
    }
    save_metrics(metrics)
    print(metrics)
    np.savez("normalization.npz", mean=mean, std=std)
    latest = torch.tensor(normalized[-12:], device=device)[None]
    scenario = latest.clone()
    scenario[0, -1, 3] += 1 / std[3]
    with torch.no_grad():
        base = model(latest)[0][0].cpu().numpy() * std + mean
        changed = model(scenario)[0][0].cpu().numpy() * std + mean
    with open("scenario_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "horizon",
                "variable",
                "base_forecast",
                "conditional_scenario",
                "difference",
            ]
        )
        for h in range(4):
            for j, name in enumerate(NAMES):
                writer.writerow(
                    [
                        h + 1,
                        name,
                        float(base[h, j]),
                        float(changed[h, j]),
                        float(changed[h, j] - base[h, j]),
                    ]
                )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    for ax, j in zip(axes, [0, 3]):
        ax.plot(truth[:, 0, j], label="observed")
        ax.plot(pred[:, 0, j], label="one-quarter forecast")
        ax.fill_between(
            np.arange(len(pred)),
            pred[:, 0, j] - 1.645 * sigma[:, 0, j],
            pred[:, 0, j] + 1.645 * sigma[:, 0, j],
            alpha=0.2,
        )
        ax.set_title(NAMES[j])
        ax.legend()
    fig.tight_layout()
    fig.savefig("forecast.png", dpi=150)
    plt.close(fig)
    log.log(
        {"test/mae_" + name: float(mae[j]) for j, name in enumerate(NAMES)},
        step=args.epochs + 1,
    )
    log.log({"test/forecast": log.Image("forecast.png")}, step=args.epochs + 1)
    log.finish()


if __name__ == "__main__":
    main()
```

## 59.5 运行与逐步检查

先执行一次不联网的程序检查：

```bash
python main.py --smoke
```

`SMOKE OK` 只说明这一小批合成输入能够完成本章的关键计算和有限值检查；它不是环境回报、测试精度，也不代表论文复现。正式实验读取真实数据或与经典环境交互，并初始化 SwanLab：

```bash
python main.py --device cuda:0
```

如果希望先确认完整数据通路，可以使用 CPU 执行正式命令。训练时长由样本量、更新次数和规划候选数决定；世界模型的在线规划可能比训练网络更耗时。不要把 CPU 计时与加速卡计时混在同一张性能比较表中。

本章正式运行只需 PyTorch、NumPy、Matplotlib 与 SwanLab，不需要启动 Gymnasium。数据首次通过官方仓库下载；若计算节点不能访问网络，将该 CSV 从官方链接下载到本章目录。`scenario_comparison.csv` 是以历史样本末端为起点的教学情景表，不是对当前年份的预测。

## 59.6 怎样解读 SwanLab 和本地结果

每次正式运行都会创建独立实验，项目为 `deep-learning-tutorial`。先检查终端输出的实验链接，再在网页里对照配置和曲线。代码逐项记录的标量来自当前计算，本文不预填任何未经运行的准确率或回报。

对强化学习，环境步数、训练更新数和 episode 数是不同预算：一次 episode 变长，本身就可能来自策略改进。如果只比较相同 episode 数，较好策略可能已经看过更多环境数据。比较算法时优先对齐真实环境交互步数，并把模型更新次数也写进配置。环境回报必须使用单独评估过程，评估期间不更新参数，也不使用训练探索噪声。

对世界模型，验证损失用于挑选检查点；真实环境回报回答模型能否支撑决策。两者不能互相代替。一步预测很准的模型仍可能在长滚动时漂移；训练数据覆盖不足的区域也可能被规划器错误地判为高奖励。应同时观察验证预测误差、规划时域以及真实闭环回报，而不能只看训练 loss。

检查 `metrics.json` 中的字段与 SwanLab 对应。检查点只保存参数和必要的归一化数据，不依赖 Python 对整个模型对象的序列化。加载权重时先构造相同结构，再使用 `torch.load(..., map_location='cpu', weights_only=True)`。不要加载来源不明的 pickle 或模型文件。

## 59.7 对照实验：每次只改变一个因素

- **持久性基线：** 先比较每个变量的 MAE 与 persistence_mae。若模型连“未来等于最近值”都无法稳定超过，应优先检查样本量、趋势处理与正则化，而不是立刻加深网络。
- **预测时域：** 同时修改 Forecaster horizon 和 windows horizon 为 1、4、8，比较各步误差，不能只把所有预测步平均后掩盖长时域退化。
- **情景敏感性：** 分别只改变最新一期失业率、或最后四期失业率，查看输出差异。把这两种输入假设写在表头，它们并不是同一个“冲击”。不要据此给政策效果下因果结论。
- **产业迁移方案：** 用真实企业/行业时间戳构造 train/val/test；增加库存平衡与产能上界的守恒检查；对行动变量明确观测机制和可干预范围；将纯预测误差、约束违规率与决策收益分开报告。

## 59.8 排查与验收

1. **先验收形状。** 环境的单个观测通常是一维向量，网络需要 batch 维。动作输入的维度、离散动作的 one-hot 编码以及序列的时间维必须与代码约定一致。
2. **再验收数值。** 损失和梯度必须有限。出现 NaN 时先检查目标值、标准差上下限、对数概率和学习率，避免通过把 NaN 替换为零来掩盖错误。
3. **核对数据边界。** 轨迹的最后一个真实观测不能被下一条轨迹的初始观测替换。训练、验证和测试按完整轨迹或时间区间分开，避免相邻窗口泄漏。
4. **核对终止语义。** `terminated` 表示环境任务真正终止；`truncated` 通常是外部时限。价值目标是否自举由真正终止决定，而环境在两者任意为真时都要 reset。有限时域任务若把剩余时间作为状态，则要另行定义终止规则。
5. **最后验收结果可重现性。** 记录种子、环境版本、交互步数、更新次数及所选模型。一个种子的提升只算一次实验现象；至少三个独立种子后再讨论稳定性。

本章完成的标志是：能够解释每个主要张量；完成小批程序检查；正式训练能生成本地权重和指标；能用独立评估解释结果；至少完成一个控制变量实验。这里提供的是学习用实验预算，不承诺在任意设备和随机种子下达到某个固定回报。

## 59.9 原始论文与官方资料

- [statsmodels 宏观数据定义与来源](https://github.com/statsmodels/statsmodels/blob/main/statsmodels/datasets/macrodata/data.py)
- [原始宏观数据 CSV](https://github.com/statsmodels/statsmodels/blob/main/statsmodels/datasets/macrodata/macrodata.csv)
- [statsmodels 时序建模文档](https://www.statsmodels.org/stable/tsa.html)

- [Gymnasium：时间截断与终止](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [SwanLab：关闭动态硬件监控](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)
