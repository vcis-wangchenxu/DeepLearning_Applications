# 第 12 章 Seq2Seq 与 Attention：从编码到条件生成

本章训练一个给定32字符前缀、续写后32字符的编码器—解码器，再加入可学习的加性Attention。它提供完整的数据、训练、验证、生成与注意力图流程。

这是固定长度的字符前缀续写，使用经典Tiny Shakespeare语料；它展示Seq2Seq的信息传递，但不冒充机器翻译系统。我们不引入分词器、padding或beam search，以便集中观察“解码器如何读取编码器输出”。

## 必要原理与形状

编码器把source变成每个位置的状态 $H=[h_1,\ldots,h_S]$。基础Seq2Seq只让解码器反复使用最后状态，形成固定向量瓶颈。Attention版本在每个生成步骤计算 $e_{t,s}=v^T\tanh(W_hh_s+W_qs_{t-1})$，再用 $a_{t,s}=\operatorname{softmax}_s(e)$ 与 $c_t=\sum_sa_{t,s}h_s$ 得到动态上下文。

解码器输入由上一目标字符的embedding与context拼接组成。训练时上一字符取真实目标，推理时取模型自己的预测。输出分类头结合当前解码隐状态与context，生成词表大小的logits。

| 对象 | 形状 |
|---|---|
| source | `[B,32]` |
| encoder memory | `[B,32,128]` |
| decoder input | `[B,32]`，开头BOS |
| logits | `[B,32,V]` |
| attention map | `[B,32,32]`，目标位置×源位置 |

右移目标是最容易写错的一步。目标是 `a b c` 时，decoder输入必须是 `BOS a b`。如果输入也是 `a b c`，模型可能直接复制当前输入得到虚高效果；如果错移两位，则监督与上下文错位。

Attention让解码步骤可以读取所有source位置；source在生成前已经已知，所以这不构成泄漏。它不能读取未来目标字符。本实现decoder使用GRUCell逐步推进，因果性由循环顺序保证，无需额外上三角mask。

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
import torch
from torch import nn

VARIANTS = ["seq2seq", "seq2seq_attention"]


class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, attention=True, dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64)
        self.encoder = nn.GRU(64, dim, batch_first=True)
        self.decoder = nn.GRUCell(64 + dim, dim)
        self.query = nn.Linear(dim, dim, bias=False) if attention else None
        self.key = nn.Linear(dim, dim, bias=False) if attention else None
        self.energy = nn.Linear(dim, 1, bias=False) if attention else None
        self.head = nn.Linear(2 * dim, vocab_size)
        self.attention = attention
        self.last_attention = None

    def forward(self, source, decoder_input):
        memory, hidden = self.encoder(self.embedding(source))
        hidden = hidden[-1]
        keys = self.key(memory) if self.attention else None
        logits, maps = [], []
        for word in self.embedding(decoder_input).unbind(1):
            if self.attention:
                scores = self.energy(
                    torch.tanh(keys + self.query(hidden).unsqueeze(1))
                ).squeeze(-1)
                weights = scores.softmax(-1)
                context = torch.bmm(weights.unsqueeze(1), memory).squeeze(1)
                maps.append(weights.detach())
            else:
                context = memory[:, -1]
            hidden = self.decoder(torch.cat([word, context], dim=-1), hidden)
            logits.append(self.head(torch.cat([hidden, context], dim=-1)))
        self.last_attention = torch.stack(maps, dim=1) if maps else None
        return torch.stack(logits, dim=1)


def build_model(name, vocab_size):
    return Seq2Seq(vocab_size, attention=name == "seq2seq_attention")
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
        experiment_name=f"ch12-{args.variant}-{'test' if args.test else 'train'}",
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
mkdir -p /root/CxW/seq_ch12_01
cd /root/CxW/seq_ch12_01
# 保存上面三个文件后执行
python main.py --variant seq2seq --smoke
python main.py --variant seq2seq --epochs 1 --device cuda:0
python main.py --variant seq2seq --epochs 20 --device cuda:0
python main.py --variant seq2seq_attention --epochs 20 --device cuda:0
python main.py --variant seq2seq --sample "First Citizen: Before we proceed"
# 确定方案后，再评估测试段
python main.py --variant seq2seq --test --device cuda:0
```

## 保存并运行注意力图脚本

该脚本使用本章自己的最佳权重和验证样本。在训练 `seq2seq_attention` 后执行 `python plot_attention.py`，生成PNG供检查；不需要重新训练。

### 文件：`plot_attention.py`

<!-- file: plot_attention.py -->
```python
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import make_loaders
from model import build_model

loaders, vocab = make_loaders("/root/CxW/data/tiny_shakespeare.txt", batch_size=1)
saved = torch.load(
    "checkpoints/seq2seq_attention.pt", map_location="cpu", weights_only=True
)
assert saved["vocab"] == vocab
model = build_model("seq2seq_attention", len(vocab)).eval()
model.load_state_dict(saved["state_dict"])
source, target = next(iter(loaders[1]))
decoder = torch.cat([torch.ones((1, 1), dtype=torch.long), target[:, :-1]], dim=1)
with torch.inference_mode():
    model(source, decoder)
plt.figure(figsize=(8, 6))
plt.imshow(model.last_attention[0].numpy(), aspect="auto", cmap="viridis")
plt.xlabel("Source character position")
plt.ylabel("Target character position")
plt.colorbar(label="Attention probability")
plt.tight_layout()
plt.savefig("results/attention.png", dpi=150)
print("Saved results/attention.png")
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

### 实验 A：固定向量与动态读取

比较 `seq2seq` 与 `seq2seq_attention` 的验证loss、困惑度与生成样例。Attention增加参数与计算，但可让不同输出位置读取不同源位置。不要只选一条看起来更好的生成结果，应在固定的一组验证前缀上比较。

### 实验 B：输入上下文长度

在本章 `data.py` 将 source_length 从32改为64、target_length保持32。划分仍在建窗口之前完成。比较更长source是否真的被模型利用；窗口总长度改变后样本数会变，记录训练token预算，不能只按epoch判断成本。

### 实验 C：注意力图

训练Attention变体后运行下面的 `plot_attention.py`。每一行沿source轴总和应接近1。图上位置集中只说明该层如何分配加权读入，不等价于某个字符是输出的唯一原因。

### 从教学任务迁移到翻译

真正翻译时source与target来自成对句子，需要分别构词表或使用共享子词表，并增加EOS与padding mask。评估还应使用生成文本的任务指标；本章验证token accuracy只是一项局部预测指标。

## 参考资料

- [Seq2Seq 原始论文](https://arxiv.org/abs/1409.3215)
- [加性Attention原始论文](https://arxiv.org/abs/1409.0473)
- [PyTorch Seq2Seq 教程](https://docs.pytorch.org/tutorials/intermediate/seq2seq_translation_tutorial.html)
- [Tiny Shakespeare 数据来源](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
