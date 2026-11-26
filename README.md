# 深度学习与神经网络应用：60章实战教材

**应用导向 · PyTorch + 必要的NumPy手动核对 · 经典数据与环境 · SwanLab云端实验**

这套教材按已经确认的七阶段、60章大纲编写，每章对应一个独立Markdown文件。前面已学习过的章节也保留，便于连贯复习；尚未学习的内容按原有顺序继续展开。

## 从这里开始

- [使用说明与代码提取](RUNNING.md)：环境、数据、SwanLab、手工复制或自动提取代码。
- [交付前验证记录](VALIDATION.md)：实际完成的代码检查，以及仍需在SCNet运行的部分。
- 下方目录：按章节直接打开教程。

每章含学习目标、必要原理和张量说明、完整代码块、运行命令、评价与可视化、对照实验、排错和主来源链接。代码按章独立，不导入前后章节文件，也不要求已有章节权重；原始数据可以共享。训练结果需要由实际运行产生，教材没有填入虚构跑分。

对于较大的研究模型，正文会标明教学结构、训练配方与原始论文的差异。目标是先跑通关键应用与评价链路，再依据官方资料扩展到完整研究配置。

## 全书目录

### 阶段1：CNN图像分类

从数据处理到经典与现代卷积网络，比较结构、训练和推理。

| 章节 | 教程 |
|---|---|
| 01 | [第 01 章 从原始 CIFAR-10 到可用的 CNN 分类器](01_CNN/01_CNN_Basics.md) |
| 02 | [第 02 章 LeNet 与 AlexNet：从小模型到多层特征提取](01_CNN/02_LeNet_AlexNet.md) |
| 03 | [第 03 章 VGG：用规则的小卷积搭建深网络](01_CNN/03_VGG.md) |
| 04 | [第 04 章 GoogLeNet 与 Inception：并行分支、降维与辅助训练](01_CNN/04_GoogLeNet_Inception.md) |
| 05 | [第 05 章 ResNet：残差连接与深层网络训练](01_CNN/05_ResNet.md) |
| 06 | [第 06 章 DenseNet：特征复用与增长率](01_CNN/06_DenseNet.md) |
| 07 | [第 07 章 MobileNet V1/V2/V3：轻量网络的实际取舍](01_CNN/07_MobileNet.md) |
| 08 | [第 08 章 EfficientNet：深度、宽度、分辨率一起扩展](01_CNN/08_EfficientNet.md) |
| 09 | [第 09 章 ConvNeXt：现代卷积骨干的组成与使用](01_CNN/09_ConvNeXt.md) |

### 阶段2：序列模型与Transformer

循环网络、注意力、Transformer、ViT、Swin与选择性状态空间模型。

| 章节 | 教程 |
|---|---|
| 10 | [第 10 章 RNN 与 BPTT：把图像当作一条序列](02_Sequence_Transformer/10_RNN_BPTT.md) |
| 11 | [第 11 章 LSTM、GRU 与双向网络：有控制地保留序列信息](02_Sequence_Transformer/11_LSTM_GRU.md) |
| 12 | [第 12 章 Seq2Seq 与 Attention：从编码到条件生成](02_Sequence_Transformer/12_Seq2Seq_Attention.md) |
| 13 | [第 13 章 Self-Attention 与多头注意力：让位置之间交换信息](02_Sequence_Transformer/13_SelfAttention_MHA.md) |
| 14 | [第 14 章 完整 Transformer：编码、交叉注意力与自回归解码](02_Sequence_Transformer/14_Transformer.md) |
| 15 | [第 15 章 ViT 与 DeiT：图像分块与教师蒸馏](02_Sequence_Transformer/15_ViT_DeiT.md) |
| 16 | [第 16 章 Swin Transformer：局部窗口与层次化视觉表示](02_Sequence_Transformer/16_Swin.md) |
| 17 | [第 17 章 Mamba 与状态空间模型：输入依赖的序列记忆](02_Sequence_Transformer/17_Mamba_SSM.md) |

### 阶段3：表征学习与生成模型

重建、生成、自监督、度量学习与图文匹配。

| 章节 | 教程 |
|---|---|
| 18 | [第 18 章　AutoEncoder 与 VAE：重建、压缩和生成](03_Representation_Generation/18_Autoencoder_VAE.md) |
| 19 | [第 19 章　GAN：从噪声生成 CIFAR-10 图像](03_Representation_Generation/19_GAN.md) |
| 20 | [第 20 章　Diffusion 与 DDPM：逐步加噪和逐步生成](03_Representation_Generation/20_Diffusion_DDPM.md) |
| 21 | [第 21 章　对比学习：SimCLR 与 MoCo 的完整小实验](03_Representation_Generation/21_SimCLR_MoCo.md) |
| 22 | [第 22 章　无显式负样本的表征学习：BYOL、DINO、MAE](03_Representation_Generation/22_BYOL_DINO_MAE.md) |
| 23 | [第 23 章　度量学习与少样本分类：Siamese 和 ProtoNet](03_Representation_Generation/23_Metric_FewShot.md) |
| 24 | [第 24 章　CLIP 与多模态：把图像和文字放入同一个向量空间](03_Representation_Generation/24_CLIP_Multimodal.md) |

### 阶段4：训练工程与部署

优化、增强、微调、AMP/DDP、压缩、ONNX与实验解释。

| 章节 | 教程 |
|---|---|
| 25 | [第25章 优化器与学习率：把一次训练变成可比较的实验](04_Training_Deployment/25_Optimizers_Schedulers.md) |
| 26 | [第26章 数据增强与正则化：MixUp、CutMix和标签平滑](04_Training_Deployment/26_Augmentation_Regularization.md) |
| 27 | [第27章 迁移学习与参数高效微调：冻结、Adapter和LoRA](04_Training_Deployment/27_Transfer_Adapter_LoRA.md) |
| 28 | [第28章 AMP、梯度累积和DDP：在SCNet上组织训练](04_Training_Deployment/28_AMP_Accumulation_DDP.md) |
| 29 | [第29章 模型压缩：蒸馏、剪枝与动态量化](04_Training_Deployment/29_Compression_Distillation_Quantization.md) |
| 30 | [第30章 ONNX部署：从训练权重到可核对的推理模型](04_Training_Deployment/30_ONNX_Deployment.md) |
| 31 | [第31章 可解释性、消融与统计：让实验结论有依据](04_Training_Deployment/31_Interpretability_Ablation_Statistics.md) |

### 阶段5：目标检测与语义分割

框预测、集合检测、像素预测、提示分割与跨域方法。

| 章节 | 教程 |
|---|---|
| 32 | [第 32 章　目标检测基础：框坐标、IoU、NMS 和 AP](05_Detection_Segmentation/32_Detection_Basics.md) |
| 33 | [第 33 章　Faster R-CNN 与 FPN：两阶段检测的完整训练链路](05_Detection_Segmentation/33_FasterRCNN_FPN.md) |
| 34 | [第 34 章　一阶段检测：SSD、YOLO 与 Anchor-free 的设计选择](05_Detection_Segmentation/34_OneStage_SSD_YOLO_FCOS.md) |
| 35 | [第 35 章　DETR：用集合预测替代候选框去重](05_Detection_Segmentation/35_DETR.md) |
| 36 | [第 36 章　语义分割：FCN 与 U-Net 的像素级预测](05_Detection_Segmentation/36_FCN_UNet.md) |
| 37 | [第 37 章　PSPNet 与 DeepLabV3+：扩大上下文并恢复边界](05_Detection_Segmentation/37_PSPNet_DeepLab.md) |
| 38 | [第 38 章　Transformer 分割：SegFormer 与 Mask2Former 的两种输出方式](05_Detection_Segmentation/38_SegFormer_Mask2Former.md) |
| 39 | [第 39 章　SAM：提示式分割的训练机制与真实模型应用](05_Detection_Segmentation/39_SAM_Promptable_Segmentation.md) |
| 40 | [第 40 章　少样本、跨域与无监督分割：先把数据协议做对](05_Detection_Segmentation/40_FewShot_Domain_Unsupervised_Segmentation.md) |

### 阶段6：强化学习网络

价值学习、策略梯度、连续控制、多智能体与离线学习。

| 章节 | 教程 |
|---|---|
| 41 | [第 41 章　从 MDP 到神经网络价值函数](06_Reinforcement_Learning/41_MDP_Bellman.md) |
| 42 | [第 42 章　DQN：从经验回放中学习动作价值](06_Reinforcement_Learning/42_DQN.md) |
| 43 | [第 43 章　策略梯度与 Actor–Critic](06_Reinforcement_Learning/43_Policy_Gradient_Actor_Critic.md) |
| 44 | [第 44 章　PPO：在可控更新范围内复用采样数据](06_Reinforcement_Learning/44_PPO.md) |
| 45 | [第 45 章　连续控制：DDPG、TD3 与 SAC](06_Reinforcement_Learning/45_DDPG_TD3_SAC.md) |
| 46 | [第 46 章　多智能体强化学习：CTDE、MAPPO 与 QMIX](06_Reinforcement_Learning/46_Multi_Agent_RL.md) |
| 47 | [第 47 章　离线强化学习与 Decision Transformer](06_Reinforcement_Learning/47_Offline_RL_Decision_Transformer.md) |

### 阶段7：世界模型与综合项目

动力学、潜空间建模、规划、想象策略与产业场景研究。

| 章节 | 教程 |
|---|---|
| 48 | [第 48 章　世界模型入门：预测一步与预测一段未来](07_World_Models/48_World_Model_Foundations.md) |
| 49 | [第 49 章　概率动力学：预测分布、模型集成与不确定性](07_World_Models/49_Probabilistic_Dynamics.md) |
| 50 | [第 50 章　PETS 与 MPC：让概率模型参与真实决策](07_World_Models/50_PETS_MPC.md) |
| 51 | [第 51 章　World Models：VAE、MDN-RNN 与控制器](07_World_Models/51_World_Models_VAE_MDN_RNN.md) |
| 52 | [第 52 章　RSSM：把记忆状态与随机状态结合起来](07_World_Models/52_RSSM.md) |
| 53 | [第 53 章　PlaNet：在潜空间中滚动规划](07_World_Models/53_PlaNet.md) |
| 54 | [第 54 章　Dreamer V1 / V2 / V3：通过想象训练策略](07_World_Models/54_Dreamer.md) |
| 55 | [第 55 章　MuZero 与 EfficientZero：学习可用于搜索的模型](07_World_Models/55_MuZero_EfficientZero.md) |
| 56 | [第 56 章　TD-MPC 与 TD-MPC2：面向决策学习潜动力学](07_World_Models/56_TD_MPC.md) |
| 57 | [第 57 章　JEPA 与 V-JEPA：预测表征而不是重建像素](07_World_Models/57_JEPA_V_JEPA.md) |
| 58 | [第 58 章　多智能体世界模型：联合预测、交互与团队规划](07_World_Models/58_Multi_Agent_World_Models.md) |
| 59 | [第 59 章　社会经济与产业世界模型：从可检验的时间序列模型开始](07_World_Models/59_Economic_World_Models.md) |
| 60 | [第 60 章　综合研究项目：世界模型对照实验与可信结果报告](07_World_Models/60_Research_Project.md) |

## 统一实验约定

1. 先跑CPU小实验检查，再启动真实数据训练；每章的烟测入口为 `python main.py --smoke`。
2. 正式训练记录到SwanLab，动态硬件监控保持关闭以兼容已有环境。
3. 验证集负责选择配置与权重，保留测试集或独立评估种子用于最后报告；使用官方验证集的检测分割教学实验会明确标成验证结果。
4. 模型名称、数据协议、输入分辨率、训练预算和评价指标一起构成实验定义，不能只按名称对比排行榜。
5. 每章单独目录运行，保存配置和原始结果；重复运行前确认该章的检查点覆盖规则。

## 交付内容

压缩包包含60篇章节正文，以及本目录、使用说明和验证记录3篇辅助文档，共63个Markdown文件。Python代码直接保留在正文代码块中；可根据使用说明一键提取。数据集、训练权重、缓存和依赖包不在ZIP内。

编写日期：2026-11-26。文档采用UTF-8编码，建议在支持数学公式和语法高亮的Markdown阅读器中打开。
