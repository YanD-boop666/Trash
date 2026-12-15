# -*- coding: utf-8 -*-
"""
train.py
====================================================================
功能：
    训练单组配置的模型，并把过程（每轮损失/准确率）、配置、最好权重、
    最终测试指标全部落盘。既可以在 PyCharm 里直接运行（默认跑“预训练基准”），
    也可以用命令行参数跑不同实验，例如：

        python train.py                                       # 预训练基准 P0
        python train.py --model gbnet50p --exp_name P1_r50    # 换 ResNet50 主干
        python train.py --model gbnet18 --exp_name S0_scratch --size 160  # 从零训练
        python train.py --mixup 0.2 --exp_name P4_mixup       # 加 Mixup
        python train.py --freeze_epochs 3 --exp_name P5_freeze3  # 先冻主干

    两套基准配置：
        PRE_CONFIG   预训练方案（默认）：224×224，ImageNet 权重，25 轮，EMA 开
        BASE_CONFIG  从零训练方案：160×160，随机初始化，45 轮

输出（results/<exp_name>/）：
        config.json     本次运行的完整超参数（保证实验可复现、条件可核对）
        history.csv     每轮的 train/val 损失、准确率、F1、学习率、耗时
        best.pt         验证集 F1 最高的那版权重（含模型名与配置，便于复现）
        summary.json    最好一轮的验证指标 + 测试集指标（文档直接引用）
====================================================================
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import torch

from config import RESULT_DIR, CKPT_DIR, NUM_CLASSES, SEED, set_seed
from model import build_model, count_parameters
from dataset import (build_datasets, build_train_loader, build_eval_loader,
                     compute_class_weights, dataset_info)
from engine import (build_criterion, build_optimizer, build_scheduler,
                    train_one_epoch, evaluate, compute_metrics, EarlyStopping,
                    ModelEMA)


# ==================================================================
# 基准配置一：预训练方案（当前主方案，追求精度）
# ==================================================================
PRE_CONFIG = {
    "exp_name": "P0_gbnet18p",
    "model": "gbnet18p",       # ResNet18 预训练主干 + CBAM + GeM
    "epochs": 25,              # 预训练微调收敛快，25 轮足够
    "batch": 64,
    "lr": 3e-4,                # 微调用小学习率，避免破坏预训练特征
    "opt": "adamw",
    "wd": 5e-4,                # 微调阶段正则略强
    "sched": "cosine",
    "warmup": 2,
    "act": "relu",             # 预训练主干固定 ReLU，此参数仅从零版生效
    "size": 224,               # 与 ImageNet 预训练一致，精度最优
    "aug": "base",
    "loss": "ce",
    "label_smoothing": 0.1,
    "gamma": 2.0,
    "dropout": 0.2,
    "balanced": False,
    "class_weight": False,
    "grad_clip": 5.0,
    "mixup": 0.0,              # Mixup 的 α（0 = 关闭）
    "cutmix": 0.0,             # CutMix 的 α（0 = 关闭）
    "freeze_epochs": 0,        # 先冻结主干的轮数（>0 生效）
    "ema": True,               # 权重滑动平均，通常 +0.3~1 个点
    "ema_decay": 0.999,
    "bb_lr_scale": 1.0,        # 主干学习率倍率（<1 表示主干用更小学习率）
    "use_cbam": True,
    "stem": "v1",              # 预训练版固定用官方 stem
    "pool": "gem",             # 消融开关：gem / avg
    "patience": 10,
    "workers": 0,
    "seed": SEED,
    "notes": "",
}

# ==================================================================
# 基准配置二：从零训练方案（作为“不使用预训练”的对照）
# ==================================================================
BASE_CONFIG = {
    "exp_name": "A0_baseline",
    "model": "gbnet18",        # 从零训练的改进版（改进 stem + CBAM + GeM）
    "epochs": 45,
    "batch": 64,
    "lr": 1e-3,
    "opt": "adamw",
    "wd": 1e-4,
    "sched": "cosine",
    "warmup": 3,
    "act": "relu",
    "size": 160,
    "aug": "base",
    "loss": "ce",
    "label_smoothing": 0.1,
    "gamma": 2.0,
    "dropout": 0.2,
    "balanced": False,
    "class_weight": False,
    "grad_clip": 5.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "freeze_epochs": 0,
    "ema": False,              # 从零训练时 EMA 收益不明显，默认关闭
    "ema_decay": 0.999,
    "bb_lr_scale": 1.0,
    "use_cbam": True,
    "stem": "v2",
    "pool": "gem",
    "patience": 12,
    "workers": 0,
    "seed": SEED,
    "notes": "",
}


# ==================================================================
# 主训练函数
# ==================================================================
def run_training(cfg: dict, verbose: bool = True) -> dict:
    """按给定配置训练一个模型并返回结果摘要。

    Parameters
    ----------
    cfg     : 超参数字典（未提供的键用 PRE_CONFIG / BASE_CONFIG 补齐）
    verbose : 是否打印每轮日志

    Returns
    -------
    dict : 汇总结果（实验名、模型、参数量、最好验证指标、测试指标、耗时）
    """
    # 以模型名判断用哪套默认配置：带 p 后缀的是预训练方案
    model_name = cfg.get("model", PRE_CONFIG["model"])
    defaults = PRE_CONFIG if model_name.endswith("p") else BASE_CONFIG
    c = {**defaults, **cfg}
    exp_name = c["exp_name"]
    out_dir = os.path.join(RESULT_DIR, exp_name)
    os.makedirs(out_dir, exist_ok=True)

    set_seed(c["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"\n{'='*78}\n[实验] {exp_name}  设备={device}")
        print(f"[配置] " + ", ".join(f"{k}={v}" for k, v in c.items()
                                    if k not in ("exp_name", "notes")))

    # ---------------- 数据 ----------------
    ds = build_datasets(c["size"], c["aug"])
    if verbose:
        print(f"[数据] {dataset_info()}")
    train_loader = build_train_loader(ds["train"], c["batch"], c["workers"],
                                      balanced=c["balanced"], seed=c["seed"])
    val_loader = build_eval_loader(ds["val"], c["batch"] * 2, c["workers"])
    test_loader = build_eval_loader(ds["test"], c["batch"] * 2, c["workers"])

    # ---------------- 模型 ----------------
    model = build_model(c["model"], NUM_CLASSES,
                        act_name=c["act"], use_cbam=c["use_cbam"],
                        stem=c["stem"], pool=c["pool"], dropout=c["dropout"]).to(device)
    n_param = count_parameters(model)
    if verbose:
        print(f"[模型] {c['model']}  参数量 {n_param/1e6:.2f} M")

    # ---------------- 损失 / 优化器 / 调度 ----------------
    class_w = compute_class_weights(ds["train"]).to(device) if c["class_weight"] else None
    criterion = build_criterion(c["loss"], c["label_smoothing"], class_w, c["gamma"])

    # 主干与新增模块可用不同学习率（判别式微调）
    if hasattr(model, "backbone_parameters") and c["bb_lr_scale"] != 1.0:
        bb_ids = {id(p) for p in model.backbone_parameters()}
        bb_params = [p for p in model.parameters() if id(p) in bb_ids]
        other = [p for p in model.parameters() if id(p) not in bb_ids]
        optimizer = torch.optim.AdamW(
            [{"params": bb_params, "lr": c["lr"] * c["bb_lr_scale"]},
             {"params": other, "lr": c["lr"]}],
            lr=c["lr"], weight_decay=c["wd"])
        if verbose:
            print(f"[优化器] 判别式学习率：主干 {c['lr']*c['bb_lr_scale']:.2e}，"
                  f"新增模块 {c['lr']:.2e}")
    else:
        optimizer = build_optimizer(model, c["opt"], c["lr"], c["wd"])

    scheduler = build_scheduler(optimizer, c["sched"], c["epochs"], c["warmup"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # ---------------- 冻结主干（两阶段微调第一步） ----------------
    backbone_params = getattr(model, "backbone_parameters", lambda: [])()
    frozen = False
    if c["freeze_epochs"] > 0 and backbone_params:
        for p in backbone_params:
            p.requires_grad = False
        frozen = True
        if verbose:
            print(f"[微调策略] 前 {c['freeze_epochs']} 轮冻结主干，只训练 CBAM+分类头")

    # ---------------- EMA ----------------
    ema = ModelEMA(model, c["ema_decay"]) if c["ema"] else None

    # ---------------- 训练循环 ----------------
    stopper = EarlyStopping(patience=c["patience"], mode="max")
    history = []
    t_start = time.time()

    for epoch in range(1, c["epochs"] + 1):
        # 到点解冻主干
        if frozen and epoch > c["freeze_epochs"]:
            for p in backbone_params:
                p.requires_grad = True
            frozen = False
            if verbose:
                print(f"  [微调策略] 第 {epoch} 轮解冻主干，开始全网络微调")

        tr = train_one_epoch(model, train_loader, criterion, optimizer, scaler,
                             device, c["grad_clip"],
                             mixup_alpha=c["mixup"], cutmix_alpha=c["cutmix"], ema=ema)

        # 用 EMA 权重做验证（更能反映最终部署效果）
        if ema is not None:
            ema.apply_shadow(model)
        va = evaluate(model, val_loader, criterion, device)
        if ema is not None:
            ema.restore(model)

        va_metrics = compute_metrics(va["y_true"], va["y_pred"])
        lr_now = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": round(tr["loss"], 5),
            "train_acc": round(tr["acc"], 5),
            "val_loss": round(va["loss"], 5),
            "val_acc": round(va["acc"], 5),
            "val_f1_macro": round(va_metrics["f1_macro"], 5),
            "lr": lr_now,
            "sec": round(tr["sec"], 2),
        }
        history.append(row)
        if verbose:
            print(f"  epoch {epoch:2d}/{c['epochs']}  "
                  f"train_loss={row['train_loss']:.4f} train_acc={row['train_acc']:.4f} | "
                  f"val_loss={row['val_loss']:.4f} val_acc={row['val_acc']:.4f} "
                  f"val_F1={row['val_f1_macro']:.4f} lr={lr_now:.2e} "
                  f"({row['sec']:.1f}s)")

        # 保存“当前最好”的权重；启用 EMA 时存 EMA 权重（与验证口径一致）
        if ema is not None:
            ema.apply_shadow(model)
        stopper.step(va_metrics["f1_macro"], model, epoch)
        if ema is not None:
            ema.restore(model)

        if scheduler is not None:
            scheduler.step()
        if stopper.stop:
            if verbose:
                print(f"  [早停] 验证 F1 连续 {c['patience']} 轮未提升，"
                      f"最好成绩出现在第 {stopper.best_epoch} 轮")
            break

    train_time = time.time() - t_start

    # ---------------- 用最好的权重做最终评测 ----------------
    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    va = evaluate(model, val_loader, criterion, device)
    te = evaluate(model, test_loader, criterion, device)
    val_m = compute_metrics(va["y_true"], va["y_pred"])
    test_m = compute_metrics(te["y_true"], te["y_pred"])

    # ---------------- 落盘 ----------------
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False, indent=2)

    import csv
    with open(os.path.join(out_dir, "history.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    torch.save({"model": c["model"], "config": c,
                "state_dict": model.state_dict(),
                "val_metrics": val_m, "test_metrics": test_m},
               os.path.join(out_dir, "best.pt"))

    summary = {
        "exp_name": exp_name,
        "model": c["model"],
        "params_M": round(n_param / 1e6, 3),
        "config": c,
        "best_epoch": stopper.best_epoch,
        "epochs_run": len(history),
        "train_time_sec": round(train_time, 1),
        "val": {k: val_m[k] for k in ("accuracy", "precision_macro", "recall_macro",
                                      "f1_macro", "f1_weighted")},
        "test": {k: test_m[k] for k in ("accuracy", "precision_macro", "recall_macro",
                                        "f1_macro", "f1_weighted")},
        "test_per_class": test_m["per_class"],
        "notes": c["notes"],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[结果] 最好轮次={stopper.best_epoch}  "
              f"验证 F1={val_m['f1_macro']:.4f} | "
              f"测试 Acc={test_m['accuracy']:.4f} F1={test_m['f1_macro']:.4f}")
        print(f"[输出] {out_dir}  用时 {train_time/60:.1f} min")
    return summary


# ==================================================================
# 命令行入口
# ==================================================================
def parse_args():
    """命令行参数：每个参数对应配置字典里的一个键。

    默认值设为 None 表示“不覆盖”，由 run_training 按模型名选择
    PRE_CONFIG（预训练）或 BASE_CONFIG（从零）补齐，
    这样同一个脚本既能跑预训练方案也能跑从零训练方案。
    """
    p = argparse.ArgumentParser(description="垃圾分类模型训练脚本（支持预训练权重）")
    p.add_argument("--exp_name", type=str, default=None, help="实验名（决定输出目录）")
    p.add_argument("--model", type=str, default=None,
                   help="预训练：gbnet18p/gbnet50p/resnet18p/resnet50p/alexnetp/"
                        "vgg16_bnp/mobilenetv3p；从零：gbnet18/resnet18/alexnet/"
                        "vgg11_bn/mobilenet_v2")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--opt", type=str, default=None, choices=["sgd", "adam", "adamw"])
    p.add_argument("--wd", type=float, default=None)
    p.add_argument("--sched", type=str, default=None, choices=["cosine", "step", "none"])
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--act", type=str, default=None,
                   choices=["relu", "gelu", "silu", "leaky"])
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--aug", type=str, default=None, choices=["none", "base", "strong"])
    p.add_argument("--loss", type=str, default=None, choices=["ce", "focal"])
    p.add_argument("--label_smoothing", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--mixup", type=float, default=None, help="Mixup 的 α（0=关闭）")
    p.add_argument("--cutmix", type=float, default=None, help="CutMix 的 α（0=关闭）")
    p.add_argument("--freeze_epochs", type=int, default=None, help="先冻结主干的轮数")
    p.add_argument("--bb_lr_scale", type=float, default=None, help="主干学习率倍率")
    p.add_argument("--no_ema", action="store_true", help="关闭权重滑动平均")
    p.add_argument("--balanced", action="store_true", help="启用平衡采样")
    p.add_argument("--class_weight", action="store_true", help="启用类别权重")
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--no_cbam", action="store_true", help="关闭 CBAM（消融）")
    p.add_argument("--stem", type=str, default=None, choices=["v1", "v2"])
    p.add_argument("--pool", type=str, default=None, choices=["gem", "avg"])
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--notes", type=str, default="")
    p.add_argument("--summary", action="store_true", help="只打印模型结构概览，不训练")
    return p.parse_args()


def main():
    a = parse_args()
    if a.summary:
        from model import model_summary
        model_name = a.model or PRE_CONFIG["model"]
        defaults = PRE_CONFIG if model_name.endswith("p") else BASE_CONFIG
        m = build_model(model_name, NUM_CLASSES,
                        use_cbam=not a.no_cbam,
                        stem=a.stem or defaults["stem"],
                        pool=a.pool or defaults["pool"],
                        dropout=a.dropout or 0.2)
        size = a.size or defaults["size"]
        print(model_summary(m, (1, 3, size, size)))
        return

    # 只把命令行里明确给出的参数覆盖到默认配置上
    cfg = {}
    for k, v in vars(a).items():
        if k == "summary":
            continue
        if k == "no_cbam":
            if v:
                cfg["use_cbam"] = False
            continue
        if k == "no_ema":
            if v:
                cfg["ema"] = False
            continue
        if v is not None:
            cfg[k] = v

    if not cfg.get("exp_name"):
        model_name = cfg.get("model", PRE_CONFIG["model"])
        defaults = PRE_CONFIG if model_name.endswith("p") else BASE_CONFIG
        cfg["exp_name"] = defaults["exp_name"]
    run_training(cfg)


if __name__ == "__main__":
    main()
