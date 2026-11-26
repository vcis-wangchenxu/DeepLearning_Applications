# 使用说明：从 Markdown 教材到独立实验

## 1. 阅读方式

这套教材按已确认的七阶段、60章应用路线编写。每一章都是一个独立Markdown文档，包含必要概念、数据处理、完整代码文件、运行命令、SwanLab观察指标、改动实验和参考来源。它是按统一实验协议整理的教材版本；并非把此前所有聊天逐字拼接。

先打开根目录的 `README.md`，通过章节链接进入正文。建议用支持数学公式和代码高亮的编辑器阅读，例如VS Code的Markdown预览或你已有的Markdown阅读器。普通文本编辑器也可以直接打开。

每章的Python文件都在该章代码块中完整给出。文件前的 `<!-- file: main.py -->` 是提取标记，不属于Python代码。可以按正文顺序手工复制，也可以使用下面提供的提取脚本。每个章节必须在自己的目录运行，避免同名的 `main.py`、`data.py`、检查点和结果相互覆盖。

## 2. 保留你的SCNet环境

教材面向已确认的Python3.11、平台适配PyTorch2.7.1、NumPy和SwanLab0.10.6。不要为了学习某一章而统一升级或替换平台torch；驱动、运行时和适配包应保持平台提供的组合。常规CNN章节直接读取CIFAR原始批次，不需要torchvision。

大部分正式训练命令默认使用 `cuda:0`。这是当前适配PyTorch的设备接口，不能据此推断卡的厂商。CPU实验用章节提供的 `--device cpu`；多数 `--smoke` 会自动使用CPU。多卡章节只有在任务实际分配多张卡且通信后端可用时才运行多进程命令。

不同专题有少量附加依赖，按需要安装，不必一次安装全部：

| 专题 | 附加依赖 | 用途 |
|---|---|---|
| 常规分类与可视化 | NumPy、Matplotlib、Pillow、SwanLab | 数据、绘图、日志 |
| DETR与集合匹配 | SciPy | 匈牙利匹配 |
| ONNX部署 | ONNX、ONNX Runtime CPU | 导出检查、推理对照 |
| 强化学习与控制世界模型 | Gymnasium；第57章视频采集另需Pygame | 经典环境交互、离屏渲染 |
| 官方大模型扩展 | 以对应章为准 | 独立核对依赖与权重 |

书中给出的教学代码和官方仓库扩展是两类运行路径。直接实验优先使用本文文件；真实SAM等官方扩展需按该章明确给出的依赖要求准备。CPU smoke成功不等于官方仓库所有扩展也通过验证。

## 3. SwanLab云端记录

你此前已经安装SwanLab并成功上传过实验。仍使用已有账号和项目 `deep-learning-tutorial`。需要重新认证时，在终端执行：

```bash
swanlab login
```

API Key只在终端或平台密钥配置中输入，不写入教材、脚本或公开日志。正式训练会调用 `swanlab.init`、记录loss/评价指标，结束时调用 `finish`。

为绕开此前显存监控的 `y_min must be less than y_max` 错误，教材在每次初始化前使用：

```python
import swanlab

swanlab.merge_settings({"probe": {"monitor": False}})
swanlab.init(project="deep-learning-tutorial", experiment_name="example")
```

这关闭动态硬件监控；手动记录的loss、准确率、回报和图像仍然可以上传。设置语义参见[SwanLab官方FAQ](https://docs.swanlab.cn/guide_cloud/experiment_track/FAQ.html)。上面只是配置示意，不是需要独立启动的一次课程实验；实际使用每章已经写好的初始化代码即可。

## 4. 数据来源与连续性

| 课程部分 | 主要数据或环境 | 处理重点 |
|---|---|---|
| CNN及视觉表征 | CIFAR-10原始Python批次 | 训练/验证/测试分离，统计量仅来自训练 |
| 序列与Transformer | CIFAR行序列、Tiny Shakespeare等 | 序列形状、因果mask、时间或文本划分 |
| 检测 | PASCAL VOC | 图像与框同步变换、difficult和AP协议 |
| 分割 | PASCAL VOC分割标注 | 图像与mask对齐、mask最近邻插值 |
| 强化学习 | FrozenLake、CartPole、Pendulum等 | 终止与截断、自举、独立评估 |
| 世界模型 | 经典环境轨迹、macrodata经济序列 | 按轨迹或时间切分，多步预测与控制分开评价 |

已有CIFAR目录继续使用：

```text
/root/CxW/data/cifar10/cifar-10-batches-py
```

应包含五个 `data_batch_*`、`test_batch` 和官方元数据。每个章节会重新编写自己的处理代码，因此从任意一章开始都不需要其他章的Python文件。不同专题对归一化、增强和标签协议可能有不同设计，以该章说明为准，不要混用某章的均值、图像范围或类别映射。

数据集、预训练权重、Python解释器与依赖包不放进本ZIP。下载来源和准备方式在相应章节中列出；这样你可以复用已经下载的数据，而不用再次下载一个庞大的教材压缩包。

## 5. 可选：自动提取完整代码块

如果不想手工复制多个代码块，把下面内容保存成压缩包解压根目录下的 `extract_code.py`。脚本只提取带文件标记的完整代码，不执行训练，也不自动安装任何依赖。默认写入新建的 `code` 子目录；目标章节目录已存在时会停止，避免覆盖你修改过的代码。

```python
import argparse
import ast
import re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--chapter", type=int, help="只提取指定章；省略则提取全部")
parser.add_argument("--out", default="code", help="输出父目录")
args = parser.parse_args()

root = Path(__file__).resolve().parent
pattern = re.compile(
    r"<!--\s*file:\s*([^>]+?)\s*-->\s*```python\s*\n(.*?)\n```",
    re.S,
)

count = 0
for document in sorted(root.glob("[0-9][0-9]_*/*[.]md")):
    number = int(document.name[:2])
    if args.chapter is not None and number != args.chapter:
        continue
    files = pattern.findall(document.read_text(encoding="utf-8"))
    if not files:
        continue
    destination = Path(args.out) / document.stem
    if destination.exists():
        raise FileExistsError(f"目标目录已存在，请保留你的修改并选择新 --out：{destination}")
    destination.mkdir(parents=True)
    seen = set()
    for filename, source in files:
        filename = filename.strip()
        if Path(filename).name != filename or not filename.endswith(".py"):
            raise ValueError(f"不支持的文件名：{filename}")
        if filename in seen:
            raise ValueError(f"章节内重复文件：{filename}")
        seen.add(filename)
        ast.parse(source, filename=filename, feature_version=(3, 11))
        (destination / filename).write_text(source + "\n", encoding="utf-8")
    count += 1
    print(f"第{number:02d}章：{destination}，{len(files)}个Python文件")

if count == 0:
    raise SystemExit("没有找到对应章节，请把脚本放在包含七个阶段文件夹的解压根目录。")
```

例如只提取第08章：

```bash
python extract_code.py --chapter 8
cd code/08_EfficientNet
python main.py --smoke
```

其他章的目录名与该章Markdown文件名去掉扩展名后一致。提取全部章节可执行：

```bash
python extract_code.py
```

然后进入需要运行的那个章节目录，按正文命令训练；不要在父目录中一次启动60个实验。每章可能有 `--variant`、`--model`、`--mode` 等不同参数，先看正文的运行命令。已经提取过第08章后再提取全部，可使用新的输出父目录，例如 `--out code_all`。

## 6. 推荐的实验步骤

1. 阅读该章“要解决什么问题”和输入/输出形状。
2. 保存该章所有完整文件，或使用提取脚本。
3. 执行该章 `--smoke`，检查最小前向、损失与梯度。
4. 准备正文指定的经典数据或环境，运行一个基础配置。
5. 在SwanLab检查指标，再做正文给出的单变量对照。
6. 配置冻结后，才报告保留测试集或独立评估种子的结果。

smoke有意使用合成输入以隔离安装、形状和梯度问题；它不是训练成绩。正式训练从真实数据或环境采样得到样本。正文中没有预先填写虚构的准确率、mAP或强化学习回报，结果由你的运行产生。

## 7. 对复杂方法的阅读约定

篇幅和教学成本较大的方法采用“主要机制的完整可训练实验+与原论文差异+官方扩展入口”的组织方式。例如小型DETR、低维观测的RSSM和简化潜空间规划，会明确说明输入、结构、目标或训练配方的简化。

“完整可运行”指该教学实验的数据、模型、损失、训练、评价和保存链路给齐；它不代表每个论文都进行了同等规模的基准复现。要复现实验排行榜，需要进一步匹配数据、骨干、预训练、训练预算、评价协议和随机种子。

所有交付前已经完成的检查，以及尚需在SCNet验证的部分，集中列在根目录 `VALIDATION.md`。遇到问题时优先对照其中的验证范围，再查看具体章节的张量、数据和版本要求。
