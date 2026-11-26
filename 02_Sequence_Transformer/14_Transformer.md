# 第 14 章 完整 Transformer：编码、交叉注意力与自回归解码

本章训练真正同时包含encoder与decoder的Transformer，完成Tiny Shakespeare前缀续写。重点是连通完整任务链：字符ID、Embedding、位置编码、编码器、带因果约束的解码器、词表预测、训练与生成。

使用PyTorch标准Transformer模块，默认两层encoder、两层decoder、维度128、四头。采用Pre-LN和GELU作为清晰稳定的教学设置，并非原论文全部超参数。没有预训练、KV cache或复杂生成策略；目标是把mask和数据流写对。

## 必要原理与形状

Encoder的self-attention读取完整source，形成上下文memory。Decoder每层包含三种主要运算：只能读取历史目标的self-attention；查询source memory的cross-attention；逐位置的前馈网络。Residual与LayerNorm连接这些子层，使特征逐层更新。

Cross-attention中Q来自decoder，K/V来自encoder，其权重形状是 `[B,h,T_target,T_source]`。它与decoder self-attention的 `[B,h,T_target,T_target]` 不是同一个矩阵。source已知而target逐步生成，两个方向的访问权限不同。

本章用正弦位置编码，偶数维sin、奇数维cos。位置表注册为buffer，会跟随设备与state_dict，但不是优化器更新的参数。Embedding乘以 $\sqrt D$ 是一种尺度设计，不意味着位置编码越大越好。

| mask | 作用 | 本章是否需要 |
|---|---|---|
| target causal mask | 禁止看到未来目标 | 需要，上三角为True |
| source padding mask | 忽略补齐位置 | 固定长度，无padding，不需要 |
| target padding mask | 忽略补齐目标位置 | 固定长度，不需要 |

训练时整段decoder输入并行计算，mask保证每个位置只利用过去。生成时逐个追加预测字符，仍然使用相同model forward。当前实现每次重算前缀，容易理解但较慢；不要把该速度视为带KV cache推理的上限。

`norm_first=True`表示先归一化再送入子层，而原始Transformer常按Post-LN描述。比较模型时记录这一差异，避免仅按“层数相同”认定是相同实现。

## 独立项目与数据准备

本章不依赖其他章节的代码、词表或权重。PyTorch2.7.1、Python3.11与SwanLab0.10.6即可运行，无需torchtext。请保留SCNet平台适配的torch，不为本章重新安装通用CUDA版。

采用经典 [char-rnn 的 Tiny Shakespeare 数据](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)。这是公开的字符语言建模小语料。若尚未下载，在有网络的终端执行：

```bash
mkdir -p /root/CxW/data
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o /root/CxW/data/tiny_shakespeare.txt
```

如果计算节点不能联网，在可联网机器下载同一文件后传到该路径。不要把HTML错误页当成语料。`--data`可以指定其他已下载位置。本章先按原始文本的连续位置切成80%/10%/10%，再在各段内创建不重叠的64字符窗口。前32字符作为source，后32字符作为target；它是固定长度前缀续写，不是句子翻译数据集。

词表只由训练段建立，ID0为未知字符、ID1为BOS。验证与测试中未在训练出现的字符映射到0。这个协议避免跨划分窗口重叠，但不等于按剧目严格隔离；若研究跨作品泛化，应按完整剧目重新划分并报告差异。


## 完整代码

### 文件：`data.py`

<!-- file: data.py -->
```python
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader


class Windows(Dataset):
    def __init__(self, text, stoi, source_length=32, target_length=32):
        self.ids = torch.tensor([stoi.get(char, 0) for char in text], dtype=torch.long)
        self.source = source_length
        self.target = target_length
        self.width = source_length + target_length
        self.count = len(self.ids) // self.width

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        start = index * self.width
        segment = self.ids[start : start + self.width]
        return segment[: self.source], segment[self.source :]


def make_loaders(path, batch_size=32, seed=42):
    text = Path(path).read_text(encoding="utf-8")
    first, second = int(0.8 * len(text)), int(0.9 * len(text))
    pieces = [text[:first], text[first:second], text[second:]]
    # 先分原始文本，再建立窗口，避免相邻重叠窗口跨越划分边界。
    vocab = ["<unk>", "<bos>"] + sorted(set(pieces[0]))
    stoi = {char: i for i, char in enumerate(vocab)}
    datasets = [Windows(piece, stoi) for piece in pieces]
    assert all(len(ds) > 0 for ds in datasets), "语料太短"
    generator = torch.Generator().manual_seed(seed)
    loaders = [
        DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(i == 0),
            generator=generator if i == 0 else None,
            num_workers=0,
        )
        for i, ds in enumerate(datasets)
    ]
    return loaders, vocab
```

### 文件：`model.py`

<!-- file: model.py -->
```python
import math
import torch
from torch import nn

VARIANTS = ["transformer", "transformer_4layers"]


class Position(nn.Module):
    def __init__(self, dim, maximum=256):
        super().__init__()
        positions = torch.arange(maximum, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        table = torch.zeros(maximum, dim)
        table[:, 0::2] = torch.sin(positions * frequency)
        table[:, 1::2] = torch.cos(positions * frequency)
        self.register_buffer("table", table.unsqueeze(0))

    def forward(self, x):
        assert x.size(1) <= self.table.size(1)
        return x + self.table[:, : x.size(1)]


class Transformer(nn.Module):
    def __init__(self, vocab_size, depth=2, dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.position = Position(dim)
        self.net = nn.Transformer(
            d_model=dim,
            nhead=4,
            num_encoder_layers=depth,
            num_decoder_layers=depth,
            dim_feedforward=4 * dim,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Linear(dim, vocab_size)
        self.scale = math.sqrt(dim)

    def forward(self, source, decoder_input):
        source_features = self.position(self.embedding(source) * self.scale)
        target_features = self.position(self.embedding(decoder_input) * self.scale)
        length = decoder_input.size(1)
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=source.device),
            diagonal=1,
        )
        hidden = self.net(source_features, target_features, tgt_mask=causal)
        return self.head(hidden)


def build_model(name, vocab_size):
    return Transformer(vocab_size, depth=4 if name == "transformer_4layers" else 2)
```

### 文件：`main.py`

<!-- file: main.py -->
```python
import argparse
import csv
import math
import random
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from data import make_loaders
from model import build_model, VARIANTS


def decoder_input(target):
    bos = torch.full((len(target), 1), 1, dtype=torch.long, device=target.device)
    return torch.cat([bos, target[:, :-1]], dim=1)


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for source, target in loader:
            source, target = source.to(device), target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(source, decoder_input(target))
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            n = target.numel()
            loss_sum += loss.item() * n
            correct += (logits.argmax(-1) == target).sum().item()
            count += n
    average = loss_sum / count
    return {
        "loss": average,
        "token_accuracy": correct / count,
        "perplexity": math.exp(average),
    }


@torch.inference_mode()
def generate(model, source, steps=32):
    model.eval()
    prefix = torch.ones((len(source), 1), dtype=torch.long, device=source.device)
    for _ in range(steps):
        next_id = model(source, prefix)[:, -1].argmax(-1, keepdim=True)
        prefix = torch.cat([prefix, next_id], dim=1)
    return prefix[:, 1:]


def smoke(variant):
    torch.set_num_threads(1)
    model = build_model(variant, vocab_size=40)
    source, target = torch.randint(2, 40, (2, 12)), torch.randint(2, 40, (2, 8))
    x = decoder_input(target)
    logits = model(source, x)
    assert logits.shape == (2, 8, 40)
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    optimizer.step()
    model.eval()
    with torch.inference_mode():
        before = model(source, x)
        changed = x.clone()
        changed[:, -1] = (changed[:, -1] + 1) % 40
        after = model(source, changed)
        torch.testing.assert_close(before[:, :-1], after[:, :-1], atol=1e-5, rtol=1e-5)
        assert generate(model, source, 4).shape == (2, 4)
    print("SMOKE OK", variant, "forward/backward/causal/generation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default=VARIANTS[0])
    parser.add_argument("--data", default="/root/CxW/data/tiny_shakespeare.txt")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--sample", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.smoke:
        smoke(args.variant)
        return
    loaders, vocab = make_loaders(args.data, args.batch_size, args.seed)
    train_loader, val_loader, test_loader = loaders
    device = torch.device(args.device)
    model = build_model(args.variant, len(vocab)).to(device)
    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    path = Path("checkpoints") / f"{args.variant}.pt"
    if args.sample or args.test:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["vocab"] == vocab, "词表与训练不一致"
        model.load_state_dict(saved["state_dict"])
    if args.sample:
        stoi = {c: i for i, c in enumerate(vocab)}
        source = torch.tensor(
            [[stoi.get(c, 0) for c in args.sample[-32:]]], device=device
        )
        output = generate(model, source)[0].tolist()
        print("Prompt:", args.sample[-32:])
        print("Continuation:", "".join(vocab[i] for i in output))
        return
    import swanlab

    swanlab.merge_settings({"probe": {"monitor": False}})
    swanlab.init(
        project="deep-learning-tutorial",
        experiment_name=f"ch14-{args.variant}-{'test' if args.test else 'train'}",
        config={
            **vars(args),
            "vocab_size": len(vocab),
            "split_sizes": [len(loader.dataset) for loader in loaders],
        },
    )
    if args.test:
        metrics = run_epoch(model, test_loader, device)
        swanlab.log({f"test/{k}": v for k, v in metrics.items()})
        print(metrics)
        swanlab.finish()
        return
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = float("inf")
    with open(f"results/{args.variant}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_ppl"])
        for epoch in range(1, args.epochs + 1):
            tr = run_epoch(model, train_loader, device, optimizer)
            va = run_epoch(model, val_loader, device)
            if va["loss"] < best:
                best = va["loss"]
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "vocab": vocab,
                        "variant": args.variant,
                        "seed": args.seed,
                    },
                    path,
                )
            swanlab.log(
                {
                    **{f"train/{k}": v for k, v in tr.items()},
                    **{f"val/{k}": v for k, v in va.items()},
                    "val/best_loss": best,
                },
                step=epoch,
            )
            writer.writerow([epoch, tr["loss"], va["loss"], va["perplexity"]])
            f.flush()
            print(epoch, "train", tr, "val", va, flush=True)
    swanlab.finish()


if __name__ == "__main__":
    main()
```

## 运行顺序

```bash
mkdir -p /root/CxW/seq_ch14_01
cd /root/CxW/seq_ch14_01
# 保存上面三个文件后执行
python main.py --variant transformer --smoke
python main.py --variant transformer --epochs 1 --device cuda:0
python main.py --variant transformer --epochs 20 --device cuda:0
python main.py --variant transformer_4layers --epochs 20 --device cuda:0
python main.py --variant transformer --sample "First Citizen: Before we proceed"
# 确定方案后，再评估测试段
python main.py --variant transformer --test --device cuda:0
```



## 训练与生成的区别

训练和验证使用 teacher forcing：decoder输入为BOS与目标序列右移一位。预测第t个字符时只能看到之前目标字符。验证loss计算的是给定真实历史的条件预测表现；生成时只能使用自己的历史输出，错误会累积。因此较低的验证loss不保证每一条生成样本都自然。

本章采用贪心生成，便于复现与调试；它不是最有多样性的采样方式。程序固定生成32个字符，没有EOS停止条件。要用于真正的变长翻译，需要加入EOS、padding mask、长度批处理与对应任务评测，不能直接把本章token accuracy叫BLEU。

## SwanLab曲线与验收

终端先执行一次 `swanlab login`。正式训练初始化云端实验，并关闭已知会在异构卡上报错的动态硬件探针；自定义训练指标仍照常记录。`train/loss`用于观察拟合，`val/loss`决定最佳checkpoint，`perplexity=exp(loss)`反映平均条件不确定性。字符级困惑度只在相同词表、切分和目标协议下比较，不能直接与词级模型数值比较。

`token_accuracy`把每个目标字符当成一个分类样本，不是整段文本完全一致的比例。根据验证集选择模型后才运行 `--test`；重复同名训练会覆盖相同权重与CSV。需要多个seed时使用不同目录保存。

`--smoke`在CPU上用合成ID完成前向、反向、更新、因果性与生成检查，不联网、不上传，也不证明真实语料收敛。测试会修改最后一个decoder输入并确认更早输出不变，这比只检查一个输出shape更能发现未来信息泄漏。

正式训练先跑一个epoch检查日志、词表和权重，再增加预算。loss从一开始异常接近0时，首先检查是否把当前target直接作为当前decoder输入；loss始终不降时检查词表、shift与学习率；生成全是同一字符时同时查看训练/验证loss与生成策略，不要只根据一个样例判断程序错误。

最佳权重保存词表，加载时验证一致。更换语料或清洗规则后不要沿用旧词表与旧模型。所有实际精度与生成质量均以你的运行结果为准，本文没有给出未运行的训练成绩。


## 本章应用实验

### 实验 A：先证明没有未来泄漏

运行 `--smoke` 的因果检查：更改decoder最后输入位置，更早的输出必须保持不变。随后在一个新试验副本中临时移除 `tgt_mask`，你应看到这个检查失败或明显改变；恢复mask后再正式训练。单看低loss很难发现泄漏，这个结构性检查更直接。

### 实验 B：两层与四层

比较 `transformer` 与 `transformer_4layers`，先固定训练token量，再记录验证loss与时间。更深模型的最佳学习率和正则化可能不同；第一组实验描述统一配方下的表现，第二组才可分别调参。

### 实验 C：生成策略

将 `argmax` 改成温度采样，例如对最后位置logits除以温度后Softmax，再用 `torch.multinomial`。设置固定随机种子，比较0.8、1.0、1.2。温度改变多样性与确定性，不会改变已训练模型的验证交叉熵。

### 应用扩展

完整Transformer适合输入输出为不同序列的任务。只有生成任务时可使用decoder-only架构；只做表示和分类时可使用encoder-only。选结构应从信息访问方式出发，而不是默认所有任务都需要encoder和decoder。

## 参考资料

- [Transformer 原始论文](https://arxiv.org/abs/1706.03762)
- [PyTorch Transformer 参数与mask](https://docs.pytorch.org/docs/2.7/generated/torch.nn.Transformer.html)
- [Tiny Shakespeare 数据来源](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
