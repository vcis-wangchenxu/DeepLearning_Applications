# 第27章 迁移学习与参数高效微调：冻结、Adapter和LoRA

> 阶段4 · 工程化训练与部署。预训练与目标任务都在本章内完成，不读取之前章节的权重。

## 27.1 应用问题与实验边界

假设已有一个识别正常朝向图片的分类器，现在只能拿到少量旋转90度的标注图像。应该全量重训、只改分类头，还是加入少量可学习参数？本章先在CIFAR-10正常朝向上训练源模型，再在每类100张旋转图像上比较四种适配方法。

这是**人为构造的域变化实验**：类别集合不变，图像来源相同，旋转改变输入分布。它适合验证微调代码与数据效率，不能代表自然图像到遥感图像的跨域效果，也不能把同一训练图像的旋转视图称为独立新样本。源训练与目标训练都从原45,000训练样本中取，目标验证和测试始终来自独立划分。

## 27.2 四种训练边界

| 方法 | 允许更新的参数 | 适合观察的问题 |
|---|---|---|
| linear | 最后的分类头 | 固定表征是否足够 |
| full | 全部网络 | 更多自由度是否在小样本上过拟合 |
| adapter | 隐藏层后的瓶颈分支+分类头 | 少量额外参数能否修正表征 |
| lora | 隐藏层低秩增量+分类头 | 低秩更新是否足够 |

`requires_grad=False`与`model.eval()`作用不同：前者控制梯度，后者控制Dropout/BatchNorm等训练行为。本章小网络没有BN和Dropout，避免冻结参数却让运行统计继续变化。迁移到含BN的模型时，固定特征提取器通常还要固定其评估状态。

LoRA保留原线性映射，并给权重增加低秩项[1]：

$$y=xW_0^T+b+\frac{\alpha}{r}xA^TB^T,\quad A\in\mathbb R^{r\times d_{in}},\ B\in\mathbb R^{d_{out}\times r}.$$

`A`随机初始化、`B`初始化为0，所以插入LoRA时模型输出保持不变；不能把两者都初始化成0，否则最开始两个矩阵都可能拿不到有效更新。这里仅对一个线性层应用LoRA，不是完整大语言模型微调实现。Adapter也把上投影初始化为0，保持相同的初始函数，方便和全量微调比较。

预训练阶段需要足够学到源任务。若源模型本来只有接近随机的准确率，后续“迁移”比较主要反映从头学习的差异，不能说明预训练迁移能力。

## 27.3 数据准备与完整代码

在独立目录保存下面的两个文件；`core.py`在本章完整给出，不来自任何其他章节。

```bash
mkdir -p /root/CxW/dl_ch27_01
cd /root/CxW/dl_ch27_01
```

已有数据目录应包含 `data_batch_1` 至 `data_batch_5`、`test_batch`；使用 `--root` 可以指定其他位置。数据来源为[CIFAR-10官网](https://www.cs.toronto.edu/~kriz/cifar.html)。每类从原训练集划出500张验证图，合计45,000训练、5,000验证；测试集10,000张独立保留。均值和标准差只由训练索引计算，Dataset负责转换float32与标准化，DataLoader负责组批。

沿用平台已有的Python3.11/PyTorch2.7.1/NumPy环境；常规部分无需torchvision。真实训练前在终端完成一次 `swanlab login`，不要把API Key写入教程或代码。`start_run`先关闭此前报错的动态硬件监控，再创建云端实验；手动记录的loss和指标不受影响。

复制顺序：先 `core.py`，再 `main.py`。正式训练默认 `cuda:0`，CPU可加 `--device cpu`。`--smoke`使用CPU合成输入进行程序检查，既不下载数据，也不初始化SwanLab；它的loss不是经典数据集上的实验成绩。

### 文件：`core.py`

<!-- file: core.py -->
```python
from pathlib import Path
import pickle
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class CIFAR(Dataset):
    def __init__(self, images, labels, indices, mean, std, rotation=0):
        self.images, self.labels, self.indices = images, labels, indices
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self.rotation = rotation

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        x = torch.from_numpy(self.images[i].copy()).float() / 255
        x = (x - self.mean) / self.std
        x = torch.rot90(x, self.rotation, (1, 2))
        return x, int(self.labels[i])


def build_data(root, batch=64, seed=42, rotation=0):
    root = Path(root)

    def read(name):
        # 只读取官方下载、来源可信的 CIFAR-10 Python batch。
        with (root / name).open("rb") as f:
            item = pickle.load(f, encoding="bytes")
        return item[b"data"].reshape(-1, 3, 32, 32), np.array(item[b"labels"])

    pieces = [read(f"data_batch_{i}") for i in range(1, 6)]
    images = np.concatenate([p[0] for p in pieces])
    labels = np.concatenate([p[1] for p in pieces])
    test_x, test_y = read("test_batch")
    rng = np.random.default_rng(seed)
    train_ids, val_ids = [], []
    for c in range(10):
        ids = rng.permutation(np.flatnonzero(labels == c))
        val_ids.extend(ids[:500])
        train_ids.extend(ids[500:])
    train_ids, val_ids = np.array(train_ids), np.array(val_ids)
    mean, std = [], []
    for c in range(3):
        channel = images[train_ids, c].astype(np.float32) / 255
        mean.append(float(channel.mean()))
        std.append(float(channel.std()))
    train = CIFAR(images, labels, train_ids, mean, std, rotation)
    val = CIFAR(images, labels, val_ids, mean, std, rotation)
    test = CIFAR(test_x, test_y, np.arange(len(test_y)), mean, std, rotation)
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train, batch_size=batch, shuffle=True, generator=generator),
        DataLoader(val, batch_size=batch),
        DataLoader(test, batch_size=batch),
    )


class Net(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(2 * width, 2 * width, 3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.hidden = nn.Linear(2 * width, 128)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        z = self.pool(self.features(x)).flatten(1)
        return self.head(torch.relu(self.hidden(z)))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return {"loss": total / n, "accuracy": correct / n}


def train_epoch(model, loader, optimizer, device):
    model.train()
    total, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return {"loss": total / n, "accuracy": correct / n}


def start_run(name, config):
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(project="deep-learning-tutorial", experiment_name=name, config=config)
    return swanlab


def fit(model, train, val, device, epochs, path, log, prefix="", lr=3e-4):
    model.to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=1e-4
    )
    best = -1.0
    for epoch in range(1, epochs + 1):
        tr = train_epoch(model, train, optimizer, device)
        va = evaluate(model, val, device)
        row = {
            f"{prefix}train/loss": tr["loss"],
            f"{prefix}train/accuracy": tr["accuracy"],
            f"{prefix}val/loss": va["loss"],
            f"{prefix}val/accuracy": va["accuracy"],
        }
        print(epoch, row, flush=True)
        log.log(row)
        if va["accuracy"] > best:
            best = va["accuracy"]
            torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def smoke(model=None):
    torch.set_num_threads(1)
    set_seed(42)
    model = Net() if model is None else model
    model.train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=1e-3
    )
    x, y = torch.randn(4, 3, 32, 32), torch.arange(4)
    loss = nn.functional.cross_entropy(model(x), y)
    loss.backward()
    grads = [
        p.grad for p in model.parameters() if p.requires_grad and p.grad is not None
    ]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert torch.isfinite(loss)
    optimizer.step()
    model.eval()
    with torch.no_grad():
        assert model(x).shape == (4, 10)
    print("SMOKE_OK", float(loss.detach()))
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
import copy
from pathlib import Path
import math
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from core import Net, build_data, set_seed, evaluate, fit, start_run, smoke


class LoRALinear(nn.Module):
    def __init__(self, base, rank=4, alpha=8):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


class AdapterLinear(nn.Module):
    def __init__(self, base, width=16):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.down = nn.Linear(base.out_features, width)
        self.up = nn.Linear(width, base.out_features)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        h = self.base(x)
        return h + self.up(torch.relu(self.down(h)))


def adapt(base, method):
    model = copy.deepcopy(base)
    model.requires_grad_(method == "full")
    if method == "lora":
        model.hidden = LoRALinear(model.hidden)
    elif method == "adapter":
        model.hidden = AdapterLinear(model.hidden)
    model.head.requires_grad_(True)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--method", choices=["linear", "full", "adapter", "lora"], default="lora"
    )
    p.add_argument("--source-epochs", type=int, default=10)
    p.add_argument("--target-epochs", type=int, default=10)
    p.add_argument("--per-class", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    set_seed(a.seed)
    if a.smoke:
        torch.set_num_threads(1)
        base = Net(8)
        x = torch.randn(2, 3, 32, 32)
        base.eval()
        for method in ["linear", "full", "adapter", "lora"]:
            model = adapt(base, method)
            model.eval()
            torch.testing.assert_close(base(x), model(x))
            smoke(model)
        return
    out = Path("results") / f"{a.method}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log = start_run("ch27-" + out.name, vars(a))
    source, source_val, _ = build_data(a.root, 64, a.seed, rotation=0)
    base = fit(
        Net(),
        source,
        source_val,
        a.device,
        a.source_epochs,
        out / "source.pt",
        log,
        prefix="source/",
    )
    target, val, test = build_data(a.root, 64, a.seed, rotation=1)
    ds = target.dataset
    local_labels = ds.labels[ds.indices]
    import numpy as np

    chosen = np.concatenate(
        [np.flatnonzero(local_labels == c)[: a.per_class] for c in range(10)]
    )
    target = DataLoader(
        Subset(ds, chosen),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(a.seed),
    )
    before = evaluate(base, val, a.device)
    log.log(
        {
            "target/before_accuracy": before["accuracy"],
            "target/train_count": len(chosen),
        }
    )
    model = adapt(base, a.method)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("trainable parameters:", count)
    log.log({"model/trainable_parameters": count})
    model = fit(
        model,
        target,
        val,
        a.device,
        a.target_epochs,
        out / "target.pt",
        log,
        prefix="target/",
        lr=1e-3,
    )
    final = evaluate(model, test, a.device)
    log.log({"test/" + k: v for k, v in final.items()})
    print("test", final)
    log.finish()


if __name__ == "__main__":
    main()
```

## 27.4 运行

```bash
python main.py --smoke
python main.py --method linear
python main.py --method full
python main.py --method adapter
python main.py --method lora
```

每条正式命令会在本章内重新预训练源模型，再适配目标任务。这样每种方法不依赖其他命令留下的权重；相同种子、相同数据、无随机层的源流程让对照更清楚，硬件本身仍可能存在非确定性。实际节省时间时可以在本章加入明确的source权重复用选项，但不能混用不同种子或不同源任务的权重。

运行顺序：创建本章core.py和main.py，执行smoke，再选一个方法正式训练。SwanLab会记录source阶段、目标域适配前准确率、target阶段曲线和可训练参数数目。`target.pt`只包含state_dict；加载时必须先按相同method构造适配结构，不能直接加载进普通Net。

## 27.5 检查微调是否按预期发生

smoke会先断言插入Adapter/LoRA前后输出一致，再进行小批次更新。正式调试时还应比较冻结参数前后的最大差值，确认其为0；只有头和适配参数应有梯度。全量微调可能拿到更高训练准确率，但在小样本上过拟合更明显，这需要目标验证集证明，不能只看参数数目推断。

对LoRA，第一次反向时A的梯度可能为0，因为B初始为0；B开始变化后A才得到有效梯度，这是设计结果，不应因此把A改成不训练。对Adapter同理，上投影初始化为0会让下投影在第一步的梯度受到影响。

本章 `per-class` 控制目标训练标签数量。默认100意味着1000张目标训练图像；验证集仍5000张。先固定验证协议，再按20/100/500每类比较数据效率，避免每次随意抽不同验证集造成结论混杂。

## 27.6 练习与验收

1. LoRA rank改为2、4、8，alpha也记录到配置；可固定alpha/r观察容量变化，或固定alpha明确比较缩放与秩的共同效应。
2. 改成旋转180度，比较linear与full的差距；这改变域偏移程度，仍不等价真实跨域。
3. 增加一个“从头训练Net”的目标小样本基线，以判断源预训练是否真的有帮助。

验收：源任务在自己的验证集上有学习迹象；目标训练/验证互不重叠；冻结参数不进入优化器；LoRA初始化保持原输出；最终评价使用目标域测试图像。若源权重加载失败，首先检查hidden包装结构和保存阶段，而不是使用 `strict=False` 忽略不匹配。

本章不涉及预训练大模型的Tokenizer、注意力层选择或量化LoRA。应用到Transformer时需明确哪些投影层加入低秩项、哪些参数和归一化层冻结，并重新测量显存与速度。

## 27.7 参考

1. [LoRA原论文](https://arxiv.org/abs/2106.09685)
2. [官方LoRA实现](https://github.com/microsoft/LoRA)
3. [PyTorch迁移学习教程](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
