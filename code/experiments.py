# -*- coding: utf-8 -*-
"""
experiments.py
====================================================================
功能：
    批量跑完本项目要求的全部实验，并把结果汇总成一张总表。

    默认执行「预训练方案」的 19 组实验（当前主方案，追求精度）：
      ① 基准 P0                     —— 目标模型默认配置，一切对比的参照
      ② 主干升级 P1                 —— ResNet50 预训练主干
      ③ 调优 P2~P8                  —— 每次只改一个因素（7 类因素，11 组）
      ④ 消融 PA1~PA2                —— 拆掉 CBAM / GeM，看各自贡献
      ⑤ 对比 PC1~PC5                —— 换网络结构（AlexNet/VGG16-BN/ResNet18/ResNet50/MobileNetV3）

    另外定义了「从零对照」组（A0_baseline），用于报告中
    “使用预训练 vs 不使用预训练”的量化对比；默认不跑，需要时手动指定。

    “控制变量”是评分重点：除被测因素外，数据集、划分、随机种子、优化器基准、
    训练轮次、输入分辨率、增强策略全部保持一致。

用法：
    python experiments.py                                     # 跑全部预训练实验
    python experiments.py --groups 从零对照                      # 补跑“从零训练”对照组
    python experiments.py --only P0_gbnet18p PC1_resnet18p    # 只跑指定实验
    python experiments.py --force                             # 忽略已有结果，全部重跑

输出：
    results/all_runs.csv        全部实验的一行一条汇总（文档表格直接来自这里）
    results/<exp_name>/...      每个实验的详细产物（见 train.py 说明）
====================================================================
"""

import os
import sys
import json
import time
import argparse
import traceback

import pandas as pd

from config import RESULT_DIR
from train import run_training, PRE_CONFIG, BASE_CONFIG

# 公共配置：
#   workers=0 —— 数据集已做“解码结果常驻内存”的缓存，多进程反而要把整块缓存
#                序列化给子进程，更慢；同时可规避 Windows 下命名管道的权限问题。
COMMON = {"workers": 0}

# ==================================================================
# 实验清单
#    group     : 分组名（用于筛选和文档归类）
#    exp_name  : 实验名（= 输出目录名）
#    overrides : 相对默认配置的改动
#    question  : 这个实验想回答什么问题（写进文档，避免“为跑而跑”）
# ==================================================================
EXPERIMENTS = [
    # ---------------- ① 基准（预训练主方案） ----------------
    dict(group="预训练", exp_name="P0_gbnet18p", overrides={},
         question="预训练主方案基准配置（ResNet18 权重 + CBAM + GeM，224×224，25 轮，EMA）"),

    # ---------------- ② 主干升级 ----------------
    dict(group="预训练", exp_name="P1_gbnet50p",
         overrides={"model": "gbnet50p", "batch": 32},
         question="把主干换成更深的 ResNet50（2048 维特征）能否提升精度，代价是多少"),
    dict(group="预训练", exp_name="P1b_g50_mixup",
         overrides={"model": "gbnet50p", "batch": 32, "mixup": 0.2},
         question="在 ResNet50 主干上再叠加 Mixup（最优组合候选）"),

    # ---------------- ③ 调优实验（每次只改一个因素） ----------------
    dict(group="预训练", exp_name="P2_lr1e-4", overrides={"lr": 1e-4},
         question="微调学习率取 1e-4 是否欠拟合"),
    dict(group="预训练", exp_name="P2_lr1e-3", overrides={"lr": 1e-3},
         question="微调学习率放大到 1e-3 是否会破坏预训练特征"),
    dict(group="预训练", exp_name="P3_ep15", overrides={"epochs": 15},
         question="预训练微调是否 15 轮就够（能否省一半时间）"),
    dict(group="预训练", exp_name="P4_mixup", overrides={"mixup": 0.2},
         question="Mixup 样本级正则对精度的影响"),
    dict(group="预训练", exp_name="P4_cutmix", overrides={"cutmix": 1.0},
         question="CutMix 与 Mixup 哪个更适合本任务"),
    dict(group="预训练", exp_name="P5_freeze3", overrides={"freeze_epochs": 3},
         question="先冻结主干 3 轮再解冻微调（两阶段）是否更稳"),
    dict(group="预训练", exp_name="P5_bblr0.1", overrides={"bb_lr_scale": 0.1},
         question="主干用小学习率、新增模块用大学习率的“判别式微调”效果"),
    dict(group="预训练", exp_name="P6_size256",
         overrides={"size": 256, "batch": 32},
         question="输入分辨率提高到 256 是否还有收益"),
    dict(group="预训练", exp_name="P7_aug_strong", overrides={"aug": "strong"},
         question="更强数据增强能否进一步抑制过拟合"),
    dict(group="预训练", exp_name="P8_bs32", overrides={"batch": 32},
         question="小批大小的梯度噪声是否提升泛化"),

    # ---------------- ④ 消融实验 ----------------
    dict(group="预训练", exp_name="PA1_nocbam", overrides={"use_cbam": False},
         question="CBAM 注意力在预训练方案里还能带来增益吗"),
    dict(group="预训练", exp_name="PA2_nogem", overrides={"pool": "avg"},
         question="GeM 池化对比全局平均池化的增益"),

    # ---------------- ⑤ 对比实验（全部预训练、条件一致） ----------------
    dict(group="预训练", exp_name="PC1_resnet18p", overrides={"model": "resnet18p"},
         question="官方 ResNet18 预训练（无 CBAM/GeM）——与目标模型参数量基本相同"),
    dict(group="预训练", exp_name="PC2_alexnetp", overrides={"model": "alexnetp"},
         question="AlexNet 预训练，57M 参数，代表早期大卷积核 + 大全连接范式"),
    dict(group="预训练", exp_name="PC3_vgg16bnp",
         overrides={"model": "vgg16_bnp", "batch": 32},
         question="VGG16-BN 预训练，138M 参数，代表“更深更简单”的范式"),
    dict(group="预训练", exp_name="PC4_mobilenetv3p", overrides={"model": "mobilenetv3p"},
         question="MobileNetV3 预训练，仅 5.5M 参数，代表极致轻量路线"),
    dict(group="预训练", exp_name="PC5_resnet50p",
         overrides={"model": "resnet50p", "batch": 32},
         question="官方 ResNet50 预训练（无 CBAM/GeM）——与 P1 对照，验证改进在大骨干上是否仍有效"),

    # ---------------- ⑥ 从零训练对照（默认不跑） ----------------
    dict(group="从零对照", exp_name="A0_baseline",
         overrides={"model": "gbnet18", "size": 160, "epochs": 45, "lr": 1e-3,
                    "wd": 1e-4, "ema": False},
         question="完全不用预训练权重的版本，用于量化“预训练带来多少提升”"),
]


# ==================================================================
# 执行
# ==================================================================
def flatten_summary(s: dict) -> dict:
    """把 summary.json 的嵌套结构拍平成一行，方便写进 csv 表格。"""
    c = s["config"]
    row = {
        "组别": "",
        "实验名": s["exp_name"],
        "模型": s["model"],
        "参数量(M)": s["params_M"],
        "轮次(实际)": s["epochs_run"],
        "最好轮次": s["best_epoch"],
        "耗时(s)": s["train_time_sec"],
        # 关键超参数（写进表里，方便核对“只改了一个因素”）
        "lr": c["lr"], "batch": c["batch"], "优化器": c["opt"], "调度": c["sched"],
        "激活": c["act"], "分辨率": c["size"], "增强": c["aug"],
        "损失": c["loss"], "标签平滑": c["label_smoothing"],
        "Mixup": c.get("mixup", 0), "CutMix": c.get("cutmix", 0),
        "冻结轮数": c.get("freeze_epochs", 0), "EMA": int(bool(c.get("ema", False))),
        "类别权重": c["class_weight"], "平衡采样": c["balanced"],
        "验证Acc": round(s["val"]["accuracy"], 4),
        "验证F1": round(s["val"]["f1_macro"], 4),
        "测试Acc": round(s["test"]["accuracy"], 4),
        "测试精确率": round(s["test"]["precision_macro"], 4),
        "测试召回率": round(s["test"]["recall_macro"], 4),
        "测试F1": round(s["test"]["f1_macro"], 4),
        "测试F1(加权)": round(s["test"]["f1_weighted"], 4),
        "备注": s.get("notes", ""),
    }
    for cls, m in s["test_per_class"].items():
        row[f"F1_{cls}"] = round(m["f1"], 4)
    return row


def _save_csv(rows, csv_path: str) -> None:
    """把本次结果与磁盘上已有的 all_runs.csv 合并后写回。

    为什么要合并：实验是分组、分批跑的（例如先跑“预训练”，再补跑“从零对照”）。
    如果每次都用本次结果直接覆盖，之前跑过的实验记录就会从总表里消失。
    合并规则：以“实验名”为主键，本次的新结果覆盖旧记录。
    """
    new_df = pd.DataFrame(rows)
    if os.path.exists(csv_path):
        try:
            old_df = pd.read_csv(csv_path)
            # 只保留本次没跑的那些，避免列不一致
            old_df = old_df[~old_df["实验名"].isin(new_df["实验名"])]
            merged = pd.concat([old_df, new_df], ignore_index=True, sort=False)
        except Exception:
            merged = new_df
    else:
        merged = new_df
    merged.to_csv(csv_path, index=False, encoding="utf-8-sig")


def _sort_and_save(rows, csv_path: str) -> pd.DataFrame:
    """按实验清单里的顺序排序后写回（让表格顺序和文档章节一致）。"""
    _save_csv(rows, csv_path)
    df = pd.read_csv(csv_path)
    order = {e["exp_name"]: k for k, e in enumerate(EXPERIMENTS)}
    df["_o"] = df["实验名"].map(order).fillna(999)
    df = df.sort_values("_o").drop(columns="_o")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return df


def rebuild_from_dirs(csv_path: str) -> pd.DataFrame:
    """扫描 results/ 下所有含 summary.json 的目录，重建 all_runs.csv。

    用途：如果中途用别的批次跑过实验、或不小心删掉了 csv，
    只要各实验的输出目录还在，就能从 summary.json 把总表完整恢复出来，
    不需要重新训练。
    """
    rows = []
    group_of = {e["exp_name"]: e["group"] for e in EXPERIMENTS}
    for name in sorted(os.listdir(RESULT_DIR)):
        d = os.path.join(RESULT_DIR, name)
        sp = os.path.join(d, "summary.json")
        if not (os.path.isdir(d) and os.path.exists(sp)):
            continue
        with open(sp, encoding="utf-8") as f:
            s = json.load(f)
        rows.append({**flatten_summary(s), "组别": group_of.get(name, "历史批次")})
    if not rows:
        print("没有找到任何 summary.json，无法重建")
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    order = {e["exp_name"]: k for k, e in enumerate(EXPERIMENTS)}
    df["_o"] = df["实验名"].map(order).fillna(999)
    df = df.sort_values(["_o", "实验名"]).drop(columns="_o")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="批量实验")
    p.add_argument("--groups", nargs="*", default=None,
                   help="只跑这些分组，例如 --groups 预训练 从零对照（默认只跑“预训练”）")
    p.add_argument("--only", nargs="*", default=None, help="只跑这些实验名")
    p.add_argument("--force", action="store_true", help="忽略已有结果，强制重跑")
    p.add_argument("--all", action="store_true", help="跑全部分组（含从零对照）")
    p.add_argument("--rebuild", action="store_true", help="不训练，仅从各实验目录的 summary.json 重建 all_runs.csv")
    args = p.parse_args()

    if args.rebuild:
        df = rebuild_from_dirs(os.path.join(RESULT_DIR, "all_runs.csv"))
        if len(df):
            print(df[["组别", "实验名", "模型", "测试Acc", "测试F1"]].to_string(index=False))
        return

    groups = args.groups
    if groups is None and not args.all:
        groups = ["预训练"]          # 默认只跑预训练方案

    todo = [e for e in EXPERIMENTS
            if (groups is None or e["group"] in groups)
            and (args.only is None or e["exp_name"] in args.only)]
    print(f"共 {len(todo)} 个实验待执行：{[e['exp_name'] for e in todo]}")

    rows = []
    fails = []
    csv_path = os.path.join(RESULT_DIR, "all_runs.csv")
    t_all = time.time()

    for i, e in enumerate(todo, 1):
        exp_dir = os.path.join(RESULT_DIR, e["exp_name"])
        summary_path = os.path.join(exp_dir, "summary.json")

        # 已跑过就复用结果（增量实验，避免重复计算）
        if os.path.exists(summary_path) and not args.force:
            print(f"\n[{i}/{len(todo)}] {e['exp_name']} 已有结果，跳过（--force 可重跑）")
            with open(summary_path, encoding="utf-8") as f:
                s = json.load(f)
            rows.append({**flatten_summary(s), "组别": e["group"]})
            continue

        # 按模型名选择默认配置：带 p 后缀的是预训练方案
        model_name = e["overrides"].get("model", PRE_CONFIG["model"])
        defaults = PRE_CONFIG if model_name.endswith("p") else BASE_CONFIG
        cfg = {**defaults, **COMMON, **e["overrides"],
               "exp_name": e["exp_name"], "notes": e["question"]}

        print(f"\n[{i}/{len(todo)}] == {e['exp_name']} ==  {e['question']}")
        try:
            s = run_training(cfg, verbose=True)
            rows.append({**flatten_summary(s), "组别": e["group"]})
        except Exception as ex:                     # 单个实验失败不影响整体
            print(f"[失败] {e['exp_name']}: {type(ex).__name__}: {ex}")
            traceback.print_exc()
            fails.append((e["exp_name"], f"{type(ex).__name__}: {ex}"))

        # 每跑完一个就落盘一次，防止中断后全部丢失
        if rows:
            _save_csv(rows, csv_path)

    # ---------------- 汇总 ----------------
    if rows:
        df = _sort_and_save(rows, csv_path)
        show = ["组别", "实验名", "模型", "测试Acc", "测试F1", "验证Acc", "耗时(s)"]
        print("\n" + "=" * 92)
        print("全部实验结果汇总（含此前批次已完成的实验）")
        print("=" * 92)
        print(df[show].to_string(index=False))
        print(f"\n[输出] {csv_path}")
        print(f"[本次] {len(rows)} 个实验，用时 {(time.time()-t_all)/60:.1f} 分钟")
    if fails:
        print("\n[失败清单]")
        for name, err in fails:
            print(f"  {name}: {err}")


if __name__ == "__main__":
    main()
