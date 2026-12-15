# -*- coding: utf-8 -*-
"""
config.py
====================================================================
功能：
    全项目共享的配置模块。集中定义目录结构、类别中英文名、随机种子、
    以及 matplotlib 中文字体设置，避免各脚本之间出现“路径写死/字体乱码”。

    其它脚本统一通过：
        from config import *
    或
        import config
    来复用这些常量。

说明：
    本文件不含任何可执行逻辑（除字体注册函数），只提供常量与工具函数。
====================================================================
"""

import os
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")          # 无 GUI 后端，保证在 PyCharm/命令行都能存图
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# 一、目录结构
#    无论从哪个工作目录运行脚本，都以本文件位置为锚点推导绝对路径。
# ------------------------------------------------------------------
CODE_DIR = os.path.dirname(os.path.abspath(__file__))       # ...\code
PROJECT_DIR = os.path.dirname(CODE_DIR)                     # ...\深度学习大作业

DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")
RAW_DIR = os.path.join(DATASET_DIR, "raw_trashnet", "dataset-resized")   # 原始图片（6个类别子目录）
PROCESSED_DIR = os.path.join(DATASET_DIR, "processed")      # 二次处理后的数据集（train/val/test）
REPORT_DIR = os.path.join(DATASET_DIR, "reports")           # 数据审查与统计产物（csv/图）
RESULT_DIR = os.path.join(CODE_DIR, "results")              # 训练与实验结果
FIG_DIR = os.path.join(RESULT_DIR, "figures")               # 训练曲线、混淆矩阵等图
CKPT_DIR = os.path.join(RESULT_DIR, "checkpoints")          # 模型权重

for _d in (PROCESSED_DIR, REPORT_DIR, RESULT_DIR, FIG_DIR, CKPT_DIR):
    os.makedirs(_d, exist_ok=True)

# ------------------------------------------------------------------
# 一·补、预训练权重缓存目录
#     torchvision 下载的 ImageNet 预训练权重默认存放在 C:\Users\<用户名>\.cache\torch。
#     部分机器（或受限环境）对该目录没有写权限，会报 PermissionError。
#     这里统一把 TORCH_HOME 指到项目内的 _torch_cache，保证一定能写入，
#     也让"权重文件放在哪"变得可预期。
#     注意：该目录只缓存下载好的权重，打包提交时可以整个删除（下次运行会自动重新下载）。
# ------------------------------------------------------------------
TORCH_CACHE = os.path.join(PROJECT_DIR, "_torch_cache")
os.makedirs(os.path.join(TORCH_CACHE, "hub", "checkpoints"), exist_ok=True)
os.environ.setdefault("TORCH_HOME", TORCH_CACHE)

# ------------------------------------------------------------------
# 二、类别定义
#    原始数据集目录名 -> 英文标准名 -> 中文显示名
#    目录名保持英文，避免 Windows 路径/编码问题；报告里显示中文。
# ------------------------------------------------------------------
CLASS_NAMES_EN = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_NAMES_ZH = {
    "cardboard": "纸板",
    "glass": "玻璃",
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
    "trash": "其他垃圾",
}
NUM_CLASSES = len(CLASS_NAMES_EN)

# ------------------------------------------------------------------
# 三、随机种子与复现性
#    深度学习实验必须固定种子，否则“调参前后差异”无法区分是参数的作用
#    还是随机波动。本项目所有随机性（划分、初始化、打乱、增强）都由该种子派生。
# ------------------------------------------------------------------
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """固定 python / numpy / torch 三处随机种子，并让 cudnn 走确定性算法。

    Parameters
    ----------
    seed : int，随机种子。默认取全局 SEED=42。
    """
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # 允许 cuDNN 做低精度加速，但同一配置下结果基本可复现
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


# ------------------------------------------------------------------
# 四、matplotlib 中文字体
#    Windows 自带 msyh.ttc（微软雅黑）/ simhei.ttf（黑体），
#    不设置的话图中的中文会全部显示成方框。
# ------------------------------------------------------------------
def setup_chinese_font() -> None:
    """把 matplotlib 的默认字体切换成中文字体，并修正负号显示为方块的问题。"""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False      # 负号正常显示
    plt.rcParams["figure.dpi"] = 130                # 默认出图分辨率
    plt.rcParams["savefig.bbox"] = "tight"          # 存图时裁掉多余白边


setup_chinese_font()
