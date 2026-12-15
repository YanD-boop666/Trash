# Trash — 基于改进残差注意力网络的生活垃圾分类

基于 PyTorch 的 6 类生活垃圾图像分类项目：以 ResNet18 为基线，引入 **CBAM 注意力**、**GeM 池化** 与 **3×3 双卷积 stem** 三处结构改进，在 TrashNet 二次加工数据集上完成 **23 组实验**（消融 / 对比 / 调参 / 预训练），覆盖数据清洗、训练调优、鲁棒性评测与可解释性分析。

## 结果速览

主线（从零训练，同数据 / 同划分 / 同超参 / 同随机种子，仅替换模型结构）：

| 模型 | 参数量 | 测试 Acc | 宏 F1 |
|---|---|---|---|
| **GBNet18（本文）** | 11.25 M | **86.43%** | **83.17%** |
| ResNet18（官方） | 11.18 M | 83.51% | 81.91% |
| MobileNetV2 | 2.23 M | 81.00% | 78.41% |
| AlexNet | 57.03 M | 69.73% | 68.06% |
| VGG11-BN | 128.80 M | 45.72% | 35.19% |

消融实验（从零训练，测试 Acc）：

| 变体 | 测试 Acc | 相对完整模型 |
|---|---|---|
| GBNet18（完整） | 86.43% | — |
| 去掉 CBAM | 84.55% | −1.88 |
| 3×3 stem 改为 7×7 | 84.34% | −2.09 |
| GeM 改为平均池化 | 83.92% | −2.51 |
| 去掉全部改进（官方 ResNet18） | 80.38% | −6.05 |

补充实验（加载 ImageNet 预训练权重）：最优 **93.95%**（ResNet18 预训练 + 全局平均池化），相对从零训练 **+7.52**；预训练主线 GBNet18-P 92.28%。
鲁棒性：暗光扰动测试集上，从零训练 33.82%，预训练 81.63%。

> 完整数值见 `code/results/tables.md`、`code/results/all_runs.csv` 与各实验目录的 `summary.json`。

## 数据集与预处理

- **原始数据**：TrashNet（Thung & Yang, Stanford CS229 2016；官方下载页 `https://huggingface.co/datasets/garythung/trashnet`，`dataset-resized.zip` 约 43 MB，512×384，6 类 2527 张）。
- **6 类**：cardboard / glass / metal / paper / plastic / trash。

预处理流程（`code/01_数据审查.py` + `code/02_数据二次处理.py`）：

| 步骤 | 内容 | 结果 |
|---|---|---|
| S1 | 解码校验 | 0 张损坏 |
| S2 | 内容哈希去重 + 标注冲突检测 | 发现 3 组同图不同标签，删除 6 张 |
| S3 | 质量过滤（Laplacian 方差 / 亮度） | 删除 124 张（共删 130 张） |
| S4 | 前景居中裁剪（背景色估计 → 通道差阈值 → 最大连通域 → 外接框+12% 留白 → 补正方形 → 224×224 JPEG q92） | 2397 张 |
| S5 | 分层划分 7:1:2（seed=42） | train 1678 / val 240 / test 479 |
| S6 | 构造扰动测试集（暗光、强光、模糊、低对比，各 479 张） | 1916 张，仅评测不训练 |

数据加工留存证据：`data_reports/audit.csv`（2527 行体检表）、`dropped_records.csv`（逐张删除原因）、`processed/metadata.csv`（由 `02_数据二次处理.py` 生成）。

## 模型结构

`code/model.py`：

- `ChannelAttention` / `SpatialAttention` / `CBAM`：CBAM 放在每个残差块**相加之前**；
- `GeM`：可学习指数 p（初值 3）的广义平均池化，替代全局平均池化；
- `BasicBlock` → `GBNet18`：3×3 双卷积 stem（替代 7×7/s2 + maxpool）→ 4 个阶段（每阶段 2 个残差块）→ GeM → Dropout 0.2 → FC；
- `build_model` 工厂：`gbnet18`（从零）、`gbnet18p` / `gbnet50p`（预训练）、以及 ResNet18 / AlexNet / VGG11-BN / MobileNetV2 等对比模型；
- 参数量 11.25 M（官方 ResNet18 为 11.18 M），性能差异可归因于结构而非参数量。

## 训练与评测

- 基准配置：AdamW、lr 1e-3、wd 1e-4、cosine 调度 + 3 轮 warmup、batch 64、160×160、45 轮、标签平滑 0.1、Dropout 0.2、梯度裁剪 5、早停 patience=12。
- `code/engine.py`：AMP 混合精度、权重 EMA、Mixup/CutMix、Focal Loss / 交叉熵、SGD/Adam/AdamW、余弦调度。
- 选模使用验证集宏 F1，测试集全程不参与调参；`code/evaluate.py` 输出混淆矩阵、PR 曲线、Grad-CAM 与扰动集指标（含 TTA 开关）。
- `code/experiments.py`：以 `overrides` 字典只改一个键的方式定义控制变量实验，支持增量运行与 `--rebuild` 重建 `all_runs.csv`。

## 目录结构

```
Trash/
├── README.md
├── requirements.txt
├── .gitignore
├── code/
│   ├── 00_下载数据集.py
│   ├── 01_数据审查.py
│   ├── 02_数据二次处理.py
│   ├── 03_生成数据说明文档.py
│   ├── config.py          # 路径、类别、随机种子等全局配置
│   ├── dataset.py         # Dataset 与数据增强
│   ├── engine.py          # 训练循环、损失/优化器/调度器、早停
│   ├── model.py           # GBNet18、CBAM、GeM、对比模型工厂
│   ├── train.py           # 单次训练入口（argparse）
│   ├── evaluate.py        # 测试集/扰动集推理、Grad-CAM、指标
│   ├── experiments.py     # 23 组实验清单与批量执行
│   ├── diagrams.py        # 结构/流程图绘制
│   ├── report_figures.py  # 报告图表
│   ├── generate_report.py # 生成 HTML 报告
│   └── results/           # 实验结果（表格、指标 json、曲线；不含 .pt 权重）
├── data_reports/          # 数据审查与加工的统计表和图片（静态快照）
└── docs/
    └── defense_notes.md   # 答辩速查要点
```

## 快速开始

环境：Python 3.10+，PyTorch ≥ 2.0（GPU 可选；CPU 也能跑但慢），其余见 `requirements.txt`。

```powershell
# 1) 安装依赖
pip install -r requirements.txt

# 2) 下载原始数据集（约 43 MB，解压到 dataset/raw_trashnet）
python code/00_下载数据集.py

# 3) 数据审查与二次处理
python code/01_数据审查.py
python code/02_数据二次处理.py
python code/03_生成数据说明文档.py

# 4) 复现主线（从零训练的 GBNet18）
python code/train.py --model gbnet18 --exp_name A0_baseline

# 5) 跑实验清单 / 重建汇总表
python code/experiments.py --all          # 全部 23 组，GPU 耗时较长
python code/experiments.py --rebuild      # 仅从各实验 summary.json 重建 all_runs.csv

# 6) 评估（指标、混淆矩阵、Grad-CAM、扰动集）
python code/evaluate.py --exp_name A0_baseline

# 7) 生成报告 HTML
python code/generate_report.py
```

说明：
- 训练权重 `code/results/<exp_name>/best.pt` 体积较大（约 2.3 GB / 23 组），未纳入仓库；按上面步骤重新训练或按需保留单个权重即可。
- 数据集目录 `dataset/` 同样被 `.gitignore` 忽略，按脚本重新生成。
- 若本机已有原始数据目录，可将其重命名为 `Trash/dataset` 后直接跳过第 2 步。

## 设计原则与经验

- 严格遵守**控制变量**：每次只改一个配置键；实验清单与结果可复现（seed=42）。
- 测试集隔离：仅根据验证集宏 F1 选模与早停。
- 改进都做了**独立消融**，并以参数量相近的官方 ResNet18 作为公平对比基线。
- 调试过程中定位到一个让改进产生负收益的实现 bug（78.50% → 86.43%），修复后三处改进合计 +6.05。

## 参考

- TrashNet: G. Thung, M. Yang. *Classification of Trash for Recyclability Status*, Stanford CS229, 2016.
- He et al. *Deep Residual Learning for Image Recognition*, CVPR 2016.
- Woo et al. *CBAM: Convolutional Block Attention Module*, ECCV 2018.
- Radenović et al. *Fine-tuning CNN Image Retrieval with No Human Annotation*, TPAMI 2018（GeM）.

## License

代码以 MIT 协议开源；TrashNet 数据集版权与使用条款归原作者及发布方所有，本项目不重新分发原始图片。
