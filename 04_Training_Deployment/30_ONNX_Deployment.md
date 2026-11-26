# 第30章 ONNX部署：从训练权重到可核对的推理模型

> 阶段4 · 工程化训练与部署。本章包含训练、导出、数值比对和ONNX Runtime CPU推理。

## 30.1 本章目标与部署边界

只拿到 `best.pt` 还不等于可以部署：调用方需要知道输入尺寸、通道顺序、数值范围、标准化参数、输出类别顺序，以及模型是否处于eval模式。本章把标准化放入导出的图中，并额外保存 `metadata.json`，使输入协议明确。

使用PyTorch2.7可用的显式 `dynamo=False` ONNX导出路径，设opset17、动态batch、固定3×32×32输入。新版本的默认导出器可能不同，所以代码显式写出选择[1]。这里选择兼容性较直观的教学路径，不要求升级平台PyTorch。

ONNX Runtime固定使用CPUExecutionProvider。得到一个能在CPU运行的ONNX文件，并不自动意味着它能在SCNet异构卡上加速；硬件部署还需要平台支持的推理引擎或执行提供器，以及算子覆盖和精度验证。

## 30.2 输入协议是模型的一部分

| 阶段 | 输入 |
|---|---|
| 训练CNN | 标准化后的float32 `[B,3,32,32]` |
| 部署包装器 | RGB、float32、范围0到1的 `[B,3,32,32]` |
| ONNX图内部 | `(rgb-mean)/std` 后进入CNN |
| 输出 | `[B,10]` logits，类别顺序写入metadata |

如果调用方又做了一次标准化，就会出现双重标准化。保存元数据是为了使这种错误可诊断，而不是依靠调用方猜测训练流程。图中不包含JPEG解码和任意尺寸缩放；外部图像须先按既定协议解码成RGB并缩放至32×32。

## 30.3 导出成功不等于预测一致

本章先用ONNX checker验证结构，再对batch=1、3、8分别运行PyTorch与ONNX Runtime，检查逐元素误差。只比较argmax可能掩盖数值偏差，特别是两个类别分数很接近时。

设参考结果为a、部署结果为b，检查：

$$|a-b|\le atol+rtol\,|a|.$$

本章使用FP32教学阈值 `atol=1e-5, rtol=1e-4`；它是检查门槛，不是所有网络所有后端的通用保证。若误差超过阈值，先定位算子与预处理差异，不要直接把阈值放大到能通过为止。

延迟测试的输入已经驻留CPU内存，排除图像解码、缩放、布局转换和传输，包含图内归一化。它展示测量流程，不等同整个应用的响应时间；两套运行时的默认线程设置也可能不同，正式性能比较应固定线程数、batch、硬件负载并重复采样。

## 30.4 数据准备与完整代码

在独立目录保存下面的两个文件；`core.py`在本章完整给出，不来自任何其他章节。

```bash
mkdir -p /root/CxW/dl_ch30_01
cd /root/CxW/dl_ch30_01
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
import json
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from core import Net, build_data, set_seed, fit, start_run


CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


class DeployModel(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1)
        )

    def forward(self, rgb):
        return self.model((rgb - self.mean) / self.std)


def export_and_check(model, path):
    import onnx
    import onnxruntime as ort

    model.cpu().eval()
    example = torch.rand(2, 3, 32, 32)
    torch.onnx.export(
        model,
        example,
        str(path),
        opset_version=17,
        dynamo=False,
        input_names=["rgb"],
        output_names=["logits"],
        dynamic_axes={"rgb": {0: "batch"}, "logits": {0: "batch"}},
    )
    onnx.checker.check_model(onnx.load(str(path)))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    max_error = 0.0
    with torch.inference_mode():
        for batch in [1, 3, 8]:
            x = torch.rand(batch, 3, 32, 32)
            expected = model(x).numpy()
            actual = session.run(["logits"], {"rgb": x.numpy()})[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            max_error = max(max_error, float(np.max(np.abs(actual - expected))))
    return session, max_error


def benchmark(model, session):
    x = torch.rand(1, 3, 32, 32)
    array = x.numpy()
    with torch.inference_mode():
        for _ in range(10):
            model(x)
            session.run(None, {"rgb": array})
        start = time.perf_counter()
        for _ in range(50):
            model(x)
        torch_ms = (time.perf_counter() - start) * 1000 / 50
        start = time.perf_counter()
        for _ in range(50):
            session.run(None, {"rgb": array})
        ort_ms = (time.perf_counter() - start) * 1000 / 50
    return torch_ms, ort_ms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/root/CxW/data/cifar10/cifar-10-batches-py")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    set_seed(42)
    if a.smoke:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            model = DeployModel(Net(8), [0.5] * 3, [0.25] * 3)
            _, error = export_and_check(model, Path(folder) / "model.onnx")
            print("SMOKE_OK dynamic batches 1/3/8, max_abs_error", error)
        return
    out = Path("results")
    out.mkdir(exist_ok=True)
    train, val, test = build_data(a.root, 64, 42)
    log = start_run("ch30-onnx", vars(a))
    model = fit(Net(), train, val, a.device, a.epochs, out / "best.pt", log)
    mean = train.dataset.mean.flatten().tolist()
    std = train.dataset.std.flatten().tolist()
    deploy = DeployModel(model.cpu(), mean, std).eval()
    session, error = export_and_check(deploy, out / "cifar10.onnx")
    correct, total = 0, 0
    for x, y in test:
        raw = (
            x * torch.tensor(std)[:, None, None] + torch.tensor(mean)[:, None, None]
        ).numpy()
        logits = session.run(["logits"], {"rgb": raw.astype(np.float32)})[0]
        correct += int((logits.argmax(1) == y.numpy()).sum())
        total += len(y)
    torch_ms, ort_ms = benchmark(deploy, session)
    metadata = {
        "input": "float32 NCHW RGB in [0,1], shape [B,3,32,32]",
        "normalization": "included inside ONNX graph",
        "mean": mean,
        "std": std,
        "classes": CLASSES,
        "opset": 17,
    }
    (out / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics = {
        "onnx/test_accuracy": correct / total,
        "onnx/max_abs_error": error,
        "latency/torch_cpu_ms": torch_ms,
        "latency/ort_cpu_ms": ort_ms,
    }
    log.log(metrics)
    print(metrics)
    log.finish()


if __name__ == "__main__":
    main()
```

## 30.5 依赖与运行

本章额外需要ONNX与ONNX Runtime CPU包，不安装或替换torch。若当前环境没有这两个包，可以安装：

```bash
python -m pip install onnx==1.18.0 onnxruntime==1.22.1
python main.py --smoke
python main.py --epochs 10
```

smoke对随机初始化网络执行真实导出、结构检查和多batch数值对照，不需要数据和SwanLab。正式运行先训练并选择最佳权重，再导出 `results/cifar10.onnx`，以ONNX Runtime遍历测试集，最后保存输入协议和类别顺序。

如果使用联网受限的计算节点，可以在平台允许的环境准备依赖wheel后按平台方式安装；本章不要求修改驱动或替换适配版torch。

## 30.6 如何使用导出的模型

推理调用的核心是：先用Pillow读取RGB图像，缩放至32×32，转float32并除255，再从HWC改成NCHW；调用 `session.run(['logits'], {'rgb': array})`；对logits取argmax并查metadata中的classes。不要把Pillow默认尺寸语义、OpenCV的BGR通道顺序和训练协议混用。

外部图片分类的实际效果取决于分布。真实高分辨率图片缩到32×32可能丢失信息；CIFAR测试准确率不能直接外推到相机图片。部署协议正确与任务泛化良好是两个需要分别验证的问题。

SwanLab记录 `onnx/test_accuracy`、最大数值差异、PyTorch CPU和ORT CPU延迟。正常情况下数值对照应在阈值内，但是否更快必须看实测，不预设运行时名称决定速度。

## 30.7 实验与验收

1. 把动态batch测试集合增加到16和64，验证导出的第0维确实动态；通道和空间尺寸仍固定。
2. 故意交换RGB与BGR，观察预测变化，再恢复正确协议，用于理解预处理错误的后果。
3. 固定线程数，再比较B=1与B=32的吞吐；不要把batch总耗时直接当单样本延迟。

验收：ONNX checker通过；batch1/3/8逐元素一致性通过；归一化只执行一次；导出前eval；测试推理不需要训练代码参与；metadata保留类别顺序。若导出失败，先查看不支持的具体算子和opset，而不是忽略导出器警告后直接发布。

## 30.8 参考

1. [PyTorch 2.7 ONNX导出](https://docs.pytorch.org/docs/2.7/onnx.html)
2. [ONNX Runtime Python API](https://onnxruntime.ai/docs/api/python/api_summary.html)
3. [ONNX checker API](https://onnx.ai/onnx/api/checker.html)
