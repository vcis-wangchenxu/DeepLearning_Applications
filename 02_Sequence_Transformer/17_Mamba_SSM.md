# 第 17 章 Mamba 与状态空间模型：输入依赖的序列记忆

本章用纯PyTorch实现一个Mamba风格的选择性状态空间块，完成字符续写，并与固定参数SSM对照。重点是理解输入依赖的步长、写入和读出如何控制记忆。

这是明确的教学实现：保留因果depthwise卷积、选择性Δ/B/C、负对角A、skip D、门控和残差；使用Python时间循环、LayerNorm与较小维度，没有官方融合scan内核、RMSNorm、推理缓存或完整初始化策略。它不是官方Mamba权重兼容实现，不能用其速度检验论文加速倍率。代码不安装CUDA专用mamba扩展，适合先在SCNet验证数学路径。

## 必要原理与形状

把每个通道的状态写作 $h_t\in\mathbb R^N$，教学递推为 $h_t=\exp(\Delta_t A)\odot h_{t-1}+\Delta_t B_tu_t$，读出 $y_t=C_t^Th_t+Du_t$。A用负指数参数化，Δ用Softplus保持正值。这样衰减项在0到1之间，但整体输出仍可能因输入、读出与网络参数而变大。

选择性版本让Δ、B、C依赖当前输入；固定版本让它们成为不依赖token的可学习参数。输入相关的Δ控制保留时间尺度，B决定写入，C决定读出。这里的逐通道状态共享每个token生成的B/C向量，A与Δ按通道变化。

| 张量 | 形状 |
|---|---|
| token embedding | B×T×128 |
| 扩展后的u与gate | B×T×256 |
| Δ | B×T×256 |
| B、C | B×T×16 |
| 循环state | B×256×16 |
| 回投影输出 | B×T×128 |

公式中的输入项采用 `ΔBu` 形式，这是本章实现所用的选择性递推约定；不要随意把它与另一套连续系统离散化公式混用。A是对角表示，不是需要显式求矩阵指数的256×256完整矩阵。

前面的卷积只能读过去。`padding=3`后截取前T个输出得到长度4的因果卷积；如果改成普通对称same padding，就可能把未来token混入当前特征。Smoke中的未来扰动检查同时覆盖这一风险。

训练把source和右移target拼成单向序列；与encoder-decoderTransformer不同，这里没有独立cross-attention。所有信息通过因果卷积和状态递推传播。数学操作量对长度线性增长，但Python逐步执行可能非常慢；并行scan的工程实现是官方高性能的重要组成。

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
import torch.nn.functional as F

VARIANTS = ["selective_ssm", "constant_ssm"]


class SelectiveBlock(nn.Module):
    def __init__(self, dim=128, state_dim=16, selective=True):
        super().__init__()
        self.inner = 2 * dim
        self.state_dim = state_dim
        self.selective = selective
        self.norm = nn.LayerNorm(dim)
        self.input = nn.Linear(dim, 2 * self.inner, bias=False)
        self.conv = nn.Conv1d(self.inner, self.inner, 4, padding=3, groups=self.inner)
        self.A_log = nn.Parameter(
            torch.arange(1, state_dim + 1).float().log().repeat(self.inner, 1)
        )
        self.D = nn.Parameter(torch.ones(self.inner))
        if selective:
            self.parameters_from_x = nn.Linear(
                self.inner, 8 + 2 * state_dim, bias=False
            )
            self.delta = nn.Linear(8, self.inner)
            nn.init.constant_(self.delta.bias, math.log(math.expm1(0.01)))
        else:
            self.delta_parameter = nn.Parameter(
                torch.full((self.inner,), math.log(math.expm1(0.01)))
            )
            self.B = nn.Parameter(torch.randn(state_dim) * 0.1)
            self.C = nn.Parameter(torch.randn(state_dim) * 0.1)
        self.output = nn.Linear(self.inner, dim, bias=False)

    def forward(self, x):
        batch, length, _ = x.shape
        u, gate = self.input(self.norm(x)).chunk(2, dim=-1)
        # 左侧因果卷积：padding产生的尾部输出截掉，不能读取未来token。
        u = F.silu(self.conv(u.transpose(1, 2))[:, :, :length].transpose(1, 2))
        if self.selective:
            delta_features, B, C = torch.split(
                self.parameters_from_x(u), [8, self.state_dim, self.state_dim], dim=-1
            )
            delta = F.softplus(self.delta(delta_features))
        else:
            delta = F.softplus(self.delta_parameter)[None, None, :].expand(
                batch, length, -1
            )
            B = self.B[None, None, :].expand(batch, length, -1)
            C = self.C[None, None, :].expand(batch, length, -1)
        A = -self.A_log.exp()
        state = x.new_zeros(batch, self.inner, self.state_dim)
        outputs = []
        for t in range(length):
            dt = delta[:, t]
            decay = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0))
            drive = dt.unsqueeze(-1) * B[:, t].unsqueeze(1) * u[:, t].unsqueeze(-1)
            state = decay * state + drive
            y = (state * C[:, t].unsqueeze(1)).sum(-1) + self.D * u[:, t]
            outputs.append(y)
        y = torch.stack(outputs, dim=1) * F.silu(gate)
        return x + self.output(y)


class SequenceSSM(nn.Module):
    def __init__(self, vocab_size, selective=True):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128)
        self.blocks = nn.Sequential(
            SelectiveBlock(selective=selective), SelectiveBlock(selective=selective)
        )
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, vocab_size)

    def forward(self, source, decoder_input):
        # 单向序列: source、BOS、此前目标。取decoder段对应的输出预测target。
        sequence = torch.cat([source, decoder_input], dim=1)
        features = self.blocks(self.embedding(sequence))
        return self.head(self.norm(features[:, source.size(1) :]))


def build_model(name, vocab_size):
    return SequenceSSM(vocab_size, selective=name == "selective_ssm")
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
        experiment_name=f"ch17-{args.variant}-{'test' if args.test else 'train'}",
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
mkdir -p /root/CxW/seq_ch17_01
cd /root/CxW/seq_ch17_01
# 保存上面三个文件后执行
python main.py --variant selective_ssm --smoke
python main.py --variant selective_ssm --epochs 1 --device cuda:0
python main.py --variant selective_ssm --epochs 20 --device cuda:0
python main.py --variant constant_ssm --epochs 20 --device cuda:0
python main.py --variant selective_ssm --sample "First Citizen: Before we proceed"
# 确定方案后，再评估测试段
python main.py --variant selective_ssm --test --device cuda:0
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

### 实验 A：选择性是否有用

比较 `selective_ssm` 与 `constant_ssm` 的验证loss、生成和耗时。选择性版本增加了输入依赖投影参数，实验结论应描述整套差异；若做严格研究，还需要匹配参数预算、训练token数与多种子。

### 实验 B：状态维度

把 `state_dim=16` 改为8或32，重新训练。状态维度影响每个通道能维护的内部记忆，不能简单理解为直接记住对应数量的字符。统计训练时间与显存，因为循环中保存的状态与反向图也会增加。

### 实验 C：长度泛化

固定训练窗口后，用更长的source检查生成，需同时调整数据与采样脚本的截断长度，避免仍只传最后32字符。模型没有固定长度位置表，但这不保证无限长度稳定或准确；应比较不同长度下的条件预测与误差。

### 通向官方实现

完成本章后，再阅读官方Mamba的selective scan、RMSNorm、状态缓存与初始化。对于BW/DTK环境，应先确认官方扩展的后端支持，不能默认可安装NVIDIA CUDA内核。即便接口可运行，也要区分数值正确性与性能适配。

## 参考资料

- [Mamba 原始论文](https://arxiv.org/abs/2312.00752)
- [Mamba 官方实现](https://github.com/state-spaces/mamba)
- [结构化状态空间模型S4](https://arxiv.org/abs/2111.00396)
- [Tiny Shakespeare 数据来源](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)
