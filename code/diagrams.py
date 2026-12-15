# -*- coding: utf-8 -*-
"""
diagrams.py
====================================================================
功能：
    用 matplotlib 画两张“示意图”，供项目文档使用（不依赖任何外部绘图软件）：
      1. draw_model_arch()      模型结构示意图（GBNet18 的完整数据流）
      2. draw_data_pipeline()   数据二次处理流水线图（S1~S6）

    两张图都输出到 数据集/reports/ 与 代码/results/figures/ 下，
    generate_report.py 生成文档时会自动调用它们。

    matplotlib 画结构图的好处：结果可复现、样式统一、能直接嵌进 PDF。
====================================================================
"""

import os

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config import (FIG_DIR, REPORT_DIR, setup_chinese_font, CLASS_NAMES_ZH,
                    CLASS_NAMES_EN)

setup_chinese_font()


# ------------------------------------------------------------------
# 内部工具
# ------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc="#E8F1FA", ec="#3070B0", fs=9, bold=False, tc="black"):
    """在坐标 (x, y) 处画一个圆角矩形，文字居中。"""
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                           linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal",
            linespacing=1.35)
    return patch


def _arrow(ax, xy_from, xy_to, color="#555555", lw=1.3, style="-|>"):
    """画一条带箭头的连线。"""
    ax.add_patch(FancyArrowPatch(xy_from, xy_to, arrowstyle=style, mutation_scale=12,
                                 linewidth=lw, color=color, shrinkA=0, shrinkB=0))


# ------------------------------------------------------------------
# 图 1：模型结构
# ------------------------------------------------------------------
def draw_model_arch(save_paths=None):
    """画 GBNet18-P（预训练版）的结构示意图。"""
    save_paths = save_paths or [
        os.path.join(FIG_DIR, "fig_model_arch.png"),
        os.path.join(REPORT_DIR, "fig_model_arch.png"),
    ]
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # ---------- 主干（一行方块，按 224×224 输入计算尺寸） ----------
    y, h = 2.75, 0.95
    blocks = [
        (0.10, 1.05, "输入\n3×224×224", "#F2F2F2", "#888888"),
        (1.30, 1.40, "Stem（官方结构）\n7×7conv(s2)+BN+ReLU\n+MaxPool3×3(s2)\n→64×56×56", "#EAF4EA", "#2E7D32"),
        (2.95, 1.30, "Stage1\n2×BasicBlock\n64×56×56\n→ CBAM①", "#E8F1FA", "#3070B0"),
        (4.45, 1.30, "Stage2\n2×BasicBlock\n128×28×28\n→ CBAM②", "#E8F1FA", "#3070B0"),
        (5.95, 1.30, "Stage3\n2×BasicBlock\n256×14×14\n→ CBAM③", "#E8F1FA", "#3070B0"),
        (7.45, 1.30, "Stage4\n2×BasicBlock\n512×7×7\n→ CBAM④", "#E8F1FA", "#3070B0"),
        (8.95, 1.30, "GeM 池化(改进②)\n512×7×7 → 512\n(p 可学习)", "#FDE2E2", "#C0392B"),
        (10.45, 1.00, "Dropout\np=0.2", "#F2F2F2", "#888888"),
        (11.60, 1.00, "全连接\n512→6", "#E4F5E4", "#2E7D32"),
        (12.75, 0.70, "softmax\n6 类概率", "#F2F2F2", "#888888"),
    ]
    for x, w, txt, fc, ec in blocks:
        _box(ax, x, y, w, h, txt, fc=fc, ec=ec, fs=7.8,
             bold=("改进" in txt))
    for i in range(len(blocks) - 1):
        x1 = blocks[i][0] + blocks[i][1]
        x2 = blocks[i + 1][0]
        _arrow(ax, (x1, y + h / 2), (x2, y + h / 2))

    ax.text(6.75, 4.55, "GBNet18-P 整体结构（ImageNet 预训练主干 + 两处改进，输入 224×224，输出 6 类）",
            ha="center", fontsize=12.5, fontweight="bold")
    ax.text(6.75, 4.15, "绿色 = ImageNet 预训练权重（保持官方结构以便加载）；红色 = 本文新增的改进模块",
            ha="center", fontsize=9.5, color="#666666")

    # ---------- 下方三个放大说明 ----------
    y2 = 0.75
    # (1) BasicBlock + CBAM
    _box(ax, 0.25, y2, 3.5, 1.5,
         "BasicBlock（每个阶段 2 个）\n"
         "x → 3×3conv → BN → ReLU\n"
         "  → 3×3conv → BN → (+x短路) → ReLU\n"
         "  → CBAM → 输出", fc="#F7F9FC", ec="#3070B0", fs=8.5)
    # (2) CBAM 细节
    _box(ax, 4.2, y2, 4.0, 1.5,
         "CBAM（每个阶段后接一个，随机初始化）\n"
         "通道注意力：AvgPool/MaxPool → MLP → σ → 乘回\n"
         "空间注意力：通道维 Avg/Max → 7×7conv → σ → 乘回",
         fc="#F7F9FC", ec="#3070B0", fs=8.5)
    # (3) 池化与损失
    _box(ax, 8.6, y2, 4.6, 1.5,
         "GeM 池化：  ( (1/|X|)·Σ x^p )^(1/p)，p 由网络学习\n"
         "损失：CrossEntropy + 标签平滑 ε=0.1\n"
         "优化：AdamW lr=3e-4 wd=5e-4，余弦退火 + 2 轮预热，权重 EMA",
         fc="#F7F9FC", ec="#2E7D32", fs=8)

    for p in save_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=150, facecolor="white")
    plt.close(fig)
    return save_paths


# ------------------------------------------------------------------
# 图 2：数据流水线
# ------------------------------------------------------------------
def draw_data_pipeline(save_paths=None):
    """画数据二次处理的 S1~S6 流水线示意图。"""
    save_paths = save_paths or [
        os.path.join(REPORT_DIR, "fig_data_pipeline.png"),
        os.path.join(FIG_DIR, "fig_data_pipeline.png"),
    ]
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.75, 5.85, "数据二次处理流水线（从公开数据集到自建数据集）",
            ha="center", fontsize=13, fontweight="bold")

    steps = [
        (0.2, 2.0, "S0 原始数据\nTrashNet 缩放版\n6 类 / 2527 张\n512×384 JPEG", "#F2F2F2", "#888888"),
        (2.6, 2.1, "S1~S3 质量过滤\n① 解码校验\n② 完全重复与标注冲突\n③ 模糊/过暗/过曝/空图", "#FDE2E2", "#C0392B"),
        (5.1, 2.1, "S4 前景居中裁剪\n背景色估计 → 前景掩码\n→ 外接框 +12% 留白\n→ 补正方形 → 224×224", "#E8F1FA", "#3070B0"),
        (7.6, 2.1, "S5 分层划分\n按类别分层 7:1:2\ntrain / val / test\n随机种子固定", "#E8F1FA", "#3070B0"),
        (10.1, 2.2, "S6 扰动测试集\n暗光/强光/模糊/低对比度\n4 套困难测试集\n用于鲁棒性评测", "#E4F5E4", "#2E7D32"),
    ]
    y = 3.15
    for x, w, txt, fc, ec in steps:
        _box(ax, x, y, w, 1.45, txt, fc=fc, ec=ec, fs=8.6, bold=(x < 0.3))
    for i in range(len(steps) - 1):
        _arrow(ax, (steps[i][0] + steps[i][1], y + 0.72), (steps[i + 1][0], y + 0.72))

    # 底部：输出规模
    _box(ax, 0.6, 0.55, 3.6, 1.5,
         "训练集 train  1678 张\n验证集 val      240 张\n测试集 test     479 张",
         fc="#FFFFFF", ec="#3070B0", fs=10)
    _box(ax, 4.6, 0.55, 3.6, 1.5,
         "扰动测试集\n4 套 × 479 张 = 1916 张\n（仅在评测时使用）",
         fc="#FFFFFF", ec="#2E7D32", fs=10)
    _box(ax, 8.6, 0.55, 4.3, 1.5,
         "元数据：metadata.csv（逐张记录来源、类别、\n子集、前景占比、清晰度）\n"
         "统计：dataset_stats.json、audit.csv",
         fc="#FFFFFF", ec="#888888", fs=9)

    _arrow(ax, (7.65, 2.15), (2.4, 2.1), color="#2E7D32", lw=1.1, style="-")
    _arrow(ax, (11.2, 2.15), (6.4, 2.1), color="#2E7D32", lw=1.1, style="-")

    for p in save_paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=150, facecolor="white")
    plt.close(fig)
    return save_paths


def make_all():
    """生成全部示意图，返回路径列表。"""
    return draw_model_arch() + draw_data_pipeline()


if __name__ == "__main__":
    for p in make_all():
        print(f"[输出] {p}")
