# 第29章 模型压缩：蒸馏、剪枝与动态量化

> 阶段4 · 工程化训练与部署。教师与学生都在本章重新训练。

## 29.1 一次完整压缩实验

训练一个宽CNN作为教师，再用相同初始化分别训练两个窄学生：一个只学习真实标签，一个同时学习教师软分布。对蒸馏学生施加30%非结构化剪枝并微调，最后对线性层做CPU动态INT8量化。产出各模型测试准确率和 `state_dict` 序列化大小。

这三个压缩操作解决的问题不同，不能统一说成“参数变少”：窄学生改变张量形状；非结构化剪枝让部分权重为0但通常不改变稠密张量大小；动态量化改变部分参数的存储和计算精度。本章不预设任何方法一定更快。

## 29.2 蒸馏目标如何实现

教师输出在温度T下变平滑，让学生看到次高概率类别的相对关系[1]：

$$L=\alpha CE(z_s,y)+(1-\alpha)T^2 KL(softmax(z_t/T)\Vert softmax(z_s/T)).$$

PyTorch的 `kl_div` 第一个参数是学生**对数概率**，第二个参数是教师概率；`reduction='batchmean'`按批次而非全部类别元素归一化。教师设为eval、关闭梯度，学生不能通过教师分支反向更新教师。

这仍然是有监督压缩，不是把教师预测当成永远正确的真值。教师错误、温度太高或软损失权重太大，都可能降低学生表现。硬标签CE作为约束仍然保留。

## 29.3 剪枝和量化的具体范围

本章对每个Conv/Linear分别按绝对值剪掉30%权重；这是逐层非结构化剪枝，不是全局剪枝，也不是通道剪枝。剪枝期间PyTorch保留原参数与掩码，微调时被掩位置持续为0[2]。训练结束才调用 `prune.remove` 把掩码结果固化；若先remove再训练，零权重可能重新长出来。

动态量化仅处理 `nn.Linear`，Conv2d仍为浮点。本章明确使用CPU评估量化模型；不能把动态量化权重移到BW卡上期待原样执行。其效果取决于CPU后端，卷积占主要计算量的小CNN通常不适合仅凭线性层量化就宣称加速。

| 模型 | 变化 | 评估设备 |
|---|---|---|
| teacher | width=64 | 训练设备 |
| student_ce | width=16，只用硬标签 | 训练设备 |
| student_kd | 同一个窄结构，加入蒸馏 | 训练设备 |
| sparse | KD学生的部分权重置零并微调 | 训练设备 |
| dynamic_int8 | KD学生的线性层动态量化 | CPU |

如果需要真实结构化压缩，应删除通道并同步调整相邻层输入维度，重新训练或微调，再测延迟。仅把通道乘0并不等价于完成结构改造。

## 29.4 数据准备与完整代码

在独立目录保存下面的两个文件；`core.py`在本章完整给出，不来自任何其他章节。

```bash
mkdir -p /root/CxW/dl_ch29_01
cd /root/CxW/dl_ch29_01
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
import io
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune
from core import Net, build_data, set_seed, evaluate, fit, start_run, smoke


def kd_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.5):
    hard = F.cross_entropy(student_logits, labels)
    soft = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    )
    return alpha * hard + (1 - alpha) * temperature**2 * soft


def add_masks(model, amount):
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name="weight", amount=amount)


def remove_masks(model):
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.remove(module, "weight")


def quantize(model):
    model = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def state_size(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return len(buffer.getvalue()) / 1024**2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--teacher-epochs", type=int, default=10)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    set_seed(42)
    if a.smoke:
        torch.set_num_threads(1)
        teacher, student = Net(16).eval(), Net(8)
        x, y = torch.randn(4, 3, 32, 32), torch.arange(4)
        loss = kd_loss(student(x), teacher(x).detach(), y)
        loss.backward()
        assert torch.isfinite(loss)
        add_masks(student, 0.3)
        smoke(student)
        remove_masks(student)
        q = quantize(student)
        assert torch.isfinite(q(x)).all()
        print("SMOKE_OK distillation/pruning/int8-linear")
        return
    out = Path("results")
    out.mkdir(exist_ok=True)
    train, val, test = build_data(a.root, 64, 42)
    log = start_run("ch29-compression", vars(a))
    teacher = fit(
        Net(64),
        train,
        val,
        a.device,
        a.teacher_epochs,
        out / "teacher.pt",
        log,
        "teacher/",
    )
    teacher.eval().requires_grad_(False)
    initial_student = Net(16)
    train.generator.manual_seed(42)
    baseline = fit(
        copy.deepcopy(initial_student),
        train,
        val,
        a.device,
        a.epochs,
        out / "student_ce.pt",
        log,
        "student_ce/",
    )
    student = copy.deepcopy(initial_student).to(a.device)
    train.generator.manual_seed(42)
    opt = torch.optim.AdamW(student.parameters(), lr=3e-4, weight_decay=1e-4)
    best = -1.0
    for epoch in range(a.epochs):
        student.train()
        total, n = 0.0, 0
        for x, y in train:
            x, y = x.to(a.device), y.to(a.device)
            with torch.no_grad():
                target = teacher(x)
            opt.zero_grad(set_to_none=True)
            loss = kd_loss(student(x), target, y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        va = evaluate(student, val, a.device)
        log.log(
            {
                "student_kd/train_loss": total / n,
                "student_kd/val_accuracy": va["accuracy"],
            }
        )
        if va["accuracy"] > best:
            best = va["accuracy"]
            torch.save(student.state_dict(), out / "student_kd.pt")
    student.load_state_dict(
        torch.load(out / "student_kd.pt", map_location=a.device, weights_only=True)
    )
    sparse = copy.deepcopy(student)
    add_masks(sparse, 0.3)
    sparse = fit(
        sparse,
        train,
        val,
        a.device,
        3,
        out / "sparse_masked.pt",
        log,
        "sparse/",
        lr=1e-4,
    )
    remove_masks(sparse)
    torch.save(sparse.state_dict(), out / "sparse.pt")
    quantized = quantize(student)
    torch.save(quantized.state_dict(), out / "dynamic_int8.pt")
    variants = {
        "teacher": teacher,
        "student_ce": baseline,
        "student_kd": student,
        "sparse": sparse,
        "dynamic_int8": quantized,
    }
    for name, model in variants.items():
        device = "cpu" if name == "dynamic_int8" else a.device
        metrics = evaluate(model, test, device)
        metrics["state_dict_MiB"] = state_size(model)
        log.log({name + "/test_" + k: v for k, v in metrics.items()})
        print(name, metrics)
    log.finish()


if __name__ == "__main__":
    main()
```

## 29.5 运行与产物

```bash
python main.py --smoke
python main.py --teacher-epochs 10 --epochs 10
```

smoke会验证蒸馏损失反向、剪枝掩码微调、移除掩码和线性层动态量化推理。正式运行按教师、硬标签学生、蒸馏学生、剪枝微调、量化评估的顺序执行。全部训练使用同一数据划分，不读取旧章节权重。

`results`包含教师、两种学生、带掩码检查点、固化剪枝结果和量化state_dict。`dynamic_int8.pt`需要先构造同样的量化模块再加载，不应加载到浮点Net。部署时建议连同构造方式、PyTorch版本和量化后端一起记录。

## 29.6 SwanLab解读

教师与学生分别有train/val曲线；学生KD训练loss包含CE和KL，不能与纯CE训练loss直接比较绝对数值。对比相同验证/测试指标，并检查教师是否确实优于学生。如果教师尚未学好，蒸馏可能传播其错误。

序列化大小使用同样的state_dict保存方式和MiB单位。带掩码的模型可能因额外保存掩码而变大；固化稀疏模型仍可能和原稠密模型一样大。这不是代码失败，而是“0值不自动压缩文件”的结果。ZIP压缩率也不能代表推理内存。

性能需要额外计时：同一CPU、同一batch、相同线程设置、预热、足够重复次数。不要把GPU浮点延迟与CPU INT8延迟混在同一排名而不标明设备。

## 29.7 练习与验收

1. 温度T改为1、2、4；固定alpha与学生初始化，观察学生相对纯CE的变化。
2. 剪枝率改为0.1、0.3、0.5，分别记录剪枝后立即评估和微调后评估，隔离结构扰动与微调恢复的作用。
3. 把学生width从16改为8，与非结构化剪枝对照；前者实际改变卷积尺寸，后者主要改变稀疏性。

验收：教师无梯度；KD方向为教师分布到学生分布；KL使用正确归一化和T²；两个学生同初始权重；剪枝微调中掩码仍存在；量化模型明确在CPU测试。若量化后端报错，检查平台是否提供对应CPU量化算子，不要改装整套GPU torch来修复它。

## 29.8 参考

1. [知识蒸馏原论文](https://arxiv.org/abs/1503.02531)
2. [PyTorch剪枝教程](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html)
3. [PyTorch 2.7动态量化API](https://docs.pytorch.org/docs/2.7/generated/torch.ao.quantization.quantize_dynamic.html)
