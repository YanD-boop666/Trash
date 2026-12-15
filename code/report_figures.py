# -*- coding: utf-8 -*-
"""
report_figures.py
====================================================================
功能：
    把 experiments.py 产出的 all_runs.csv 汇总成“写文档直接用”的图和表：
      1. 主线（从零训练）的对比图与消融图
      2. 补充线（ImageNet 预训练）的对比图
      3. 两套调优实验的分组柱状图（T1~T9 / P2~P8）
      4. 自动生成 Markdown 表格（results/tables.md）

用法：
    python report_figures.py

输出：
    results/figures/cmp_models_scratch.png   主线：目标模型 vs 4 个从零基线
    results/figures/cmp_ablation_scratch.png 主线：消融实验
    results/figures/cmp_models_pre.png       补充线：预训练模型对比
    results/figures/cmp_tuning_T*.png        主线调优分组图
    results/figures/cmp_tuning_P*.png        补充线调优分组图
    results/tables.md                        全部表格（Markdown）
====================================================================
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import RESULT_DIR, FIG_DIR, setup_chinese_font

setup_chinese_font()

CSV_PATH = os.path.join(RESULT_DIR, "all_runs.csv")

# 主线（从零训练）的展示顺序
SCRATCH_MODELS = [("A0_baseline", "GBNet18\n(设计版)"), ("A1_no_cbam", "GBNet18\n(修正版)"),
                  ("C1_resnet18", "ResNet18"), ("C4_mobilenet_v2", "MobileNetV2"),
                  ("C2_alexnet", "AlexNet"), ("C3_vgg11_bn", "VGG11-BN")]

# 补充线（预训练）的展示顺序
PRE_MODELS = [("P1_gbnet50p", "GBNet50-P\n(本文)"), ("PC3_vgg16bnp", "VGG16-BN"),
              ("PC4_mobilenetv3p", "MobileNetV3"), ("PA1_nocbam", "R18-P\n(无CBAM)"),
              ("PC1_resnet18p", "ResNet18-P"), ("PC5_resnet50p", "ResNet50-P"),
              ("P0_gbnet18p", "GBNet18-P\n(设计版)")]

# 调优分组：(文件名前缀, 标题, 成员)
TUNING_GROUPS = [
    ("T1", "T1 学习率", ["A0_baseline", "T1_lr3e-4", "T1_lr3e-3"]),
    ("T2", "T2 批大小", ["A0_baseline", "T2_bs32", "T2_bs128"]),
    ("T3", "T3 优化器", ["A0_baseline", "T3_sgd", "T3_adam"]),
    ("T4", "T4 学习率调度", ["A0_baseline", "T4_step", "T4_none"]),
    ("T5", "T5 损失函数与正则", ["A0_baseline", "T5_ls0", "T5_focal"]),
    ("T6", "T6 激活函数", ["A0_baseline", "T6_gelu", "T6_silu"]),
    ("T7", "T7 输入分辨率", ["A0_baseline", "T7_size128", "T7_size192"]),
    ("T8", "T8 数据增强强度", ["A0_baseline", "T8_aug_none", "T8_aug_strong"]),
    ("T9", "T9 类别不平衡处理", ["A0_baseline", "T9_classweight", "T9_balanced"]),
    ("P2", "P2 微调学习率", ["P0_gbnet18p", "P2_lr1e-4", "P2_lr1e-3"]),
    ("P4", "P4 样本级正则", ["P0_gbnet18p", "P4_mixup", "P4_cutmix"]),
    ("P6", "P6 分辨率与主干", ["P0_gbnet18p", "P6_size256", "P1_gbnet50p"]),
]


def md_table(df, cols, headers=None) -> str:
    """把 DataFrame 的指定列渲染成 Markdown 表格文本。"""
    headers = headers or cols
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            # '实验名' 是索引列，不在 columns 里
            v = r.name if c == '实验名' else r[c]
            vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def plot_models(df, path, order, title):
    """模型对比图（准确率 + 宏 F1 双柱）。"""
    names = [n for n, _ in order if n in df.index]
    labels = [lab for n, lab in order if n in df.index]
    acc = df.loc[names, "测试Acc"].values * 100
    f1 = df.loc[names, "测试F1"].values * 100
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    w = 0.38
    b1 = ax.bar(x - w / 2, acc, w, label="准确率", color="#4C78A8", edgecolor="black", lw=0.4)
    b2 = ax.bar(x + w / 2, f1, w, label="宏 F1", color="#F58518", edgecolor="black", lw=0.4)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8,
                    f"{b.get_height():.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, max(acc.max(), f1.max()) * 1.18)
    ax.set_title(title, fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ablation(df, path, order, title):
    """消融图：设计版标红、修正版标绿，其余浅蓝。"""
    names = [n for n, _ in order if n in df.index]
    labels = [lab for n, lab in order if n in df.index]
    vals = df.loc[names, "测试Acc"].values * 100
    colors = ["#E45756" if n == "A0_baseline" else ("#54A24B" if n == "A1_no_cbam" else "#9ecae1")
              for n in names]

    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    bars = ax.bar(np.arange(len(names)), vals, color=colors, edgecolor="black", lw=0.5, width=0.6)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.6, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("测试准确率 (%)")
    ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_tuning_groups(df):
    """为每个调优分组画一张图（基准为红虚线）。"""
    for prefix, title, names in TUNING_GROUPS:
        sub = df.reindex([n for n in names if n in df.index])
        if len(sub) < 2:
            continue
        base_name = names[0]
        labels = ["基准" if n == base_name else n.split("_", 1)[1] for n in sub.index]
        colors = ["#B0B0B0" if n == base_name else "#4C78A8" for n in sub.index]
        x = np.arange(len(sub))

        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
        for ax, col, ylab in [(axes[0], "测试Acc", "测试准确率 (%)"),
                              (axes[1], "测试F1", "测试宏平均 F1 (%)")]:
            vals = sub[col].values * 100
            bars = ax.bar(x, vals, color=colors, edgecolor="black", lw=0.5, width=0.6)
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v + 0.7, f"{v:.2f}",
                        ha="center", fontsize=8.5)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.5)
            ax.set_ylabel(ylab)
            ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
            ax.grid(axis="y", alpha=0.3)
            if base_name in sub.index:
                ax.axhline(vals[list(sub.index).index(base_name)], color="red", ls="--",
                           lw=1.0, alpha=0.7)
        fig.suptitle(f"{title}：对测试集指标的影响（红虚线为基准）", fontsize=10.5)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"cmp_tuning_{prefix}.png"), dpi=130)
        plt.close(fig)


def make_tables(df) -> str:
    """生成文档需要的 Markdown 表格。"""
    parts = []

    base = df.reindex(["A0_baseline"]).dropna(how="all")
    parts.append("## 表 1 主线基准（从零训练）\n")
    parts.append(md_table(base, ["实验名", "模型", "参数量(M)", "验证Acc", "验证F1",
                                 "测试Acc", "测试F1", "耗时(s)"]))

    tun = df[df.index.str.startswith("T")]
    if len(tun):
        parts.append("\n## 表 2 主线调优实验\n")
        parts.append(md_table(tun, ["实验名", "lr", "batch", "优化器", "调度", "激活",
                                    "分辨率", "增强", "测试Acc", "测试F1"],
                              ["实验", "学习率", "批大小", "优化器", "调度", "激活",
                               "分辨率", "增强", "测试Acc", "测试F1"]))

    cmp_scratch = df.reindex([n for n, _ in SCRATCH_MODELS]).dropna(how="all")
    parts.append("\n## 表 3 主线对比（从零训练）\n")
    parts.append(md_table(cmp_scratch, ["实验名", "模型", "参数量(M)", "验证Acc",
                                        "测试Acc", "测试精确率", "测试召回率", "测试F1"],
                          ["实验", "模型", "参数量(M)", "验证Acc", "测试Acc",
                           "精确率", "召回率", "F1"]))

    abl = df.reindex(["A0_baseline", "A1_no_cbam", "A2_stem_v1",
                      "A3_pool_avg", "A4_no_improve"]).dropna(how="all")
    parts.append("\n## 表 4 主线消融\n")
    parts.append(md_table(abl, ["实验名", "模型", "验证Acc", "验证F1", "测试Acc", "测试F1"],
                          ["实验", "模型", "验证Acc", "验证F1", "测试Acc", "测试F1"]))

    pre = df[df.index.str.startswith("P")]
    if len(pre):
        parts.append("\n## 表 5 补充实验（ImageNet 预训练）\n")
        parts.append(md_table(pre.sort_values("测试Acc", ascending=False),
                              ["实验名", "模型", "参数量(M)", "验证Acc", "验证F1",
                               "测试Acc", "测试F1", "耗时(s)"],
                              ["实验", "模型", "参数量(M)", "验证Acc", "验证F1",
                               "测试Acc", "测试F1", "耗时(s)"]))
    return "\n".join(parts)


def main() -> None:
    if not os.path.exists(CSV_PATH):
        raise SystemExit(f"找不到 {CSV_PATH}，请先运行 experiments.py")
    df = pd.read_csv(CSV_PATH).set_index("实验名")
    print(f"读入 {len(df)} 条实验记录")
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_models(df, os.path.join(FIG_DIR, "cmp_models_scratch.png"), SCRATCH_MODELS,
                "主线（从零训练）：目标模型与 4 个基线网络")
    plot_ablation(df, os.path.join(FIG_DIR, "cmp_ablation_scratch.png"),
                  [("A0_baseline", "完整版\n(3×3stem+CBAM+GeM)"),
                   ("A1_no_cbam", "去掉CBAM\n(3×3stem+GeM)"),
                   ("A2_stem_v1", "去掉3×3stem\n(7×7stem+CBAM+GeM)"),
                   ("A3_pool_avg", "去掉GeM\n(3×3stem+CBAM+GAP)"),
                   ("A4_no_improve", "三处全关")],
                  "消融实验：逐项拆解三处改进（绿=修正版）")

    if df.index.str.startswith("P").any():
        plot_models(df, os.path.join(FIG_DIR, "cmp_models_pre.png"), PRE_MODELS,
                    "补充实验（ImageNet 预训练）：目标模型与 5 个基线")

    plot_tuning_groups(df)

    tables = make_tables(df)
    with open(os.path.join(RESULT_DIR, "tables.md"), "w", encoding="utf-8") as f:
        f.write(tables + "\n")

    print("\n===== 关键数字（按验证集 F1 排序看的选模口径） =====")
    for name in ["A0_baseline", "A1_no_cbam", "C1_resnet18",
                 "P1_gbnet50p", "PC5_resnet50p", "PC1_resnet18p"]:
        if name in df.index:
            r = df.loc[name]
            print(f"{name:<18s} 验证F1={float(r['验证F1']):.4f}  测试Acc={float(r['测试Acc']):.4f}")
    print(f"\n[输出] 图 -> {FIG_DIR}\n[输出] 表 -> {os.path.join(RESULT_DIR, 'tables.md')}")


if __name__ == "__main__":
    main()
