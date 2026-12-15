# -*- coding: utf-8 -*-
"""
evaluate.py
====================================================================
功能：
    对某个已训练好的实验做“完整评测 + 出图”，生成文档需要的全部图表：
      1. 测试集指标：Accuracy / Precision / Recall / F1（宏平均、加权）、
         逐类 P/R/F1、混淆矩阵
      2. 训练过程曲线：损失、准确率、验证 F1、学习率
      3. 混淆矩阵热力图（计数 + 按行归一化）
      4. 逐类 P/R/F1 柱状图
      5. 错误样本可视化（模型判错的图，附真实/预测标签与置信度）
      6. Grad-CAM 可视化（模型做决策时“看”了哪里）
      7. 鲁棒性评测：在光照/模糊扰动测试集上的精度与 F1

用法：
    python evaluate.py                        # 默认评测 A0_baseline
    python evaluate.py --exp_name C1_resnet18 # 评测任意一组的权重
    python evaluate.py --exp_name A0_baseline --no_gradcam  # 跳过 Grad-CAM

输出：
    results/<exp_name>/eval.json        本次评测的全部数值指标
    results/<exp_name>/figures/*.png    图（训练曲线、混淆矩阵、Grad-CAM 等）
====================================================================
"""

import os
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import cm

from config import (RESULT_DIR, FIG_DIR, NUM_CLASSES, CLASS_NAMES_EN,
                    CLASS_NAMES_ZH, PROCESSED_DIR, set_seed, setup_chinese_font)
from model import build_model
from dataset import (build_datasets, build_eval_loader, build_perturbed_loaders,
                     IMAGENET_MEAN, IMAGENET_STD, build_eval_transform)
from engine import build_criterion, evaluate, compute_metrics

setup_chinese_font()


# ==================================================================
# 一、加载训练好的模型
# ==================================================================
def load_run(exp_name: str, device: torch.device):
    """从 results/<exp_name>/best.pt 恢复模型与配置。

    Returns
    -------
    model, cfg, ckpt
    """
    ckpt_path = os.path.join(RESULT_DIR, exp_name, "best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到权重：{ckpt_path}（请先跑 experiments.py）")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["model"], NUM_CLASSES, act_name=cfg["act"],
                        use_cbam=cfg["use_cbam"], stem=cfg["stem"],
                        pool=cfg["pool"], dropout=cfg["dropout"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt


# ==================================================================
# 二、Grad-CAM
# ==================================================================
def get_target_layer(model, model_name: str):
    """返回用于 Grad-CAM 的目标层（最后一个带空间信息的卷积阶段）。

    Grad-CAM 需要“既有通道又有空间位置”的特征图，通常取最后一个
    卷积阶段（尺寸最小的那一层），它的每个位置对应原图的一大块区域。
    """
    name = model_name.lower()
    if name in ("gbnet18", "gbnet18p", "gbnet50p"):    # 本项目的改进模型
        return model.layer4
    if name in ("resnet18", "resnet18p", "resnet50", "resnet50p"):
        return model.layer4
    if name in ("alexnet", "alexnetp"):
        return model.features[12]                   # 最后一个卷积层
    if name in ("vgg11_bn", "vgg16_bnp"):
        return model.features[-1]
    if name in ("mobilenet_v2", "mobilenetv3p"):
        return model.features[-1]
    raise ValueError(f"未为 {model_name} 定义 Grad-CAM 层")


# ==================================================================
# 二·补、测试时增强（TTA）
# ==================================================================
@torch.no_grad()
def evaluate_tta(model, loader, device, scales=(1.0,), use_flip: bool = True) -> dict:
    """带测试时增强（Test-Time Augmentation）的评测。

    原理：
        对同一张测试图生成多个“等价视图”（水平翻转、不同尺度后再中心裁剪），
        分别前向得到 softmax 概率，最后**取平均**再 argmax。
        因为不同视图的误差不完全相关，平均能显著降低方差，
        经验上在图像分类里通常有 1~2 个点的提升，且不需要重新训练。

    Parameters
    ----------
    scales    : 尺度列表，例如 (1.0, 1.15) 表示原尺度 + 放大 15% 后中心裁剪
    use_flip  : 是否加入水平翻转视图

    Returns
    -------
    dict : 与 engine.evaluate 相同结构（loss, acc, y_true, y_pred, y_prob）
    """
    model.eval()
    size = int(loader.dataset[0][0].shape[-1])       # 训练时的输入边长
    ys, ps, probs = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        views = []
        for s in scales:
            if abs(s - 1.0) < 1e-6:
                v = x
            else:
                # 先放大/缩小，再中心裁剪回训练尺寸，保持与训练分布一致
                big = F.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)
                side = min(big.shape[-2:])
                off = (side - size) // 2
                v = big[:, :, off:off + size, off:off + size]
                if v.shape[-1] != size:              # 兜底：尺寸不齐时直接插值回去
                    v = F.interpolate(v, size=(size, size), mode="bilinear", align_corners=False)
            views.append(v)
            if use_flip:
                views.append(torch.flip(v, dims=[3]))

        acc_prob = None
        for v in views:
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(v)
            p = torch.softmax(logits.float(), dim=1)
            acc_prob = p if acc_prob is None else acc_prob + p
        acc_prob = acc_prob / len(views)             # 所有视图概率取平均

        ys.append(y.cpu().numpy())
        ps.append(acc_prob.argmax(1).cpu().numpy())
        probs.append(acc_prob.cpu().numpy())

    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    y_prob = np.concatenate(probs)
    return {"loss": 0.0, "acc": float((y_true == y_pred).mean()),
            "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}


class GradCAM:
    """Grad-CAM 实现（Selvaraju et al., ICCV 2017）。

    原理：
        1. 前向拿到目标层特征 A（C x h x w）
        2. 对目标类别的分数做反向传播，得到梯度 dA
        3. 通道权重 α_c = 对 dA 做全局平均池化（每个通道一个标量）
        4. 热力图 L = ReLU( Σ_c α_c * A_c )，再归一化到 0~1
    热力图放大到原图尺寸后叠加显示，越亮的区域对分类结果贡献越大。
    """

    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        # 保存前向激活
        self._h1 = layer.register_forward_hook(self._save_act)
        # 保存反向梯度（全量 backward hook，兼容新版 torch）
        self._h2 = layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.acts = out

    def _save_grad(self, module, grad_in, grad_out):
        self.grads = grad_out[0]

    def __call__(self, x: torch.Tensor, class_idx: int = None):
        """返回 (热力图 ndarray h x w, 预测类别索引)。"""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        pred = int(logits.argmax(1).item())
        target = pred if class_idx is None else class_idx
        score = logits[0, target]
        score.backward()

        acts = self.acts.detach()[0]                 # C x h x w
        grads = self.grads.detach()[0]               # C x h x w
        weights = grads.mean(dim=(1, 2), keepdim=True)          # 通道权重 α_c
        cam = F.relu((weights * acts).sum(dim=0))               # 加权求和 + ReLU
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), pred

    def remove(self):
        self._h1.remove()
        self._h2.remove()


def overlay_cam(img_tensor: torch.Tensor, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """把 Grad-CAM 热力图叠加到原图上，返回可视化用的 uint8 数组。"""
    # 反归一化到 0~1 的真实像素
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img_tensor.cpu() * std + mean).clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()
    h, w = img.shape[:2]

    cam_img = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                         dtype=np.float32) / 255.0
    heat = cm.jet(cam_img)[..., :3]
    out = (1 - alpha) * img + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


# ==================================================================
# 三、各类图表
# ==================================================================
def plot_training_curves(history_csv: str, save_path: str) -> None:
    """画训练过程的损失/准确率/F1/学习率四条曲线。"""
    import pandas as pd
    df = pd.read_csv(history_csv)
    ep = df["epoch"].values

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(ep, df["train_loss"], "o-", ms=3, label="训练损失")
    axes[0, 0].plot(ep, df["val_loss"], "s-", ms=3, label="验证损失")
    axes[0, 0].set_title("损失曲线")
    axes[0, 0].set_xlabel("轮次")
    axes[0, 0].set_ylabel("交叉熵损失")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(ep, df["train_acc"] * 100, "o-", ms=3, label="训练准确率")
    axes[0, 1].plot(ep, df["val_acc"] * 100, "s-", ms=3, label="验证准确率")
    axes[0, 1].set_title("准确率曲线")
    axes[0, 1].set_xlabel("轮次")
    axes[0, 1].set_ylabel("准确率 (%)")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(ep, df["val_f1_macro"] * 100, "^-", ms=3, color="#54A24B")
    best_i = int(df["val_f1_macro"].idxmax())
    axes[1, 0].scatter([df["epoch"][best_i]], [df["val_f1_macro"][best_i] * 100],
                       color="red", zorder=5, label=f"最优轮次 {int(df['epoch'][best_i])}")
    axes[1, 0].set_title("验证集宏平均 F1")
    axes[1, 0].set_xlabel("轮次")
    axes[1, 0].set_ylabel("F1 (%)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(ep, df["lr"], "-", lw=1.6, color="#E45756")
    axes[1, 1].set_title("学习率变化")
    axes[1, 1].set_xlabel("轮次")
    axes[1, 1].set_ylabel("学习率")
    axes[1, 1].set_yscale("log")
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle("训练过程曲线", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, save_path: str, title: str = "混淆矩阵") -> None:
    """画混淆矩阵：左图是样本计数，右图是按行归一化的比例。"""
    labels = [CLASS_NAMES_ZH[c] for c in CLASS_NAMES_EN]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for ax, mat, ttl, fmt in [
        (axes[0], cm, "样本计数", "d"),
        (axes[1], cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), "按真实类别归一化", ".2f"),
    ]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(ttl)
        # 在每个格子里写数值，颜色深的地方用白字
        thresh = mat.max() / 2.0
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                        color="white" if mat[i, j] > thresh else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


def plot_per_class(per_class: dict, save_path: str) -> None:
    """画逐类的精确率/召回率/F1 分组柱状图，并标注样本数。"""
    labels = [CLASS_NAMES_ZH[c] for c in CLASS_NAMES_EN]
    P = [per_class[c]["precision"] * 100 for c in CLASS_NAMES_EN]
    R = [per_class[c]["recall"] * 100 for c in CLASS_NAMES_EN]
    F = [per_class[c]["f1"] * 100 for c in CLASS_NAMES_EN]
    n = [per_class[c]["support"] for c in CLASS_NAMES_EN]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    w = 0.26
    ax.bar(x - w, P, w, label="精确率", color="#4C78A8", edgecolor="black", lw=0.4)
    ax.bar(x, R, w, label="召回率", color="#F58518", edgecolor="black", lw=0.4)
    ax.bar(x + w, F, w, label="F1", color="#54A24B", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n(n={c})" for l, c in zip(labels, n)])
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("逐类别精确率 / 召回率 / F1（测试集）")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


@torch.no_grad()
def plot_error_samples(model, dataset, y_true, y_pred, y_prob, device,
                       save_path: str, n_show: int = 8) -> None:
    """把判错的测试样本画出来，附“真实类别 -> 预测类别(置信度)”。

    这是分析模型失败模式最直接的手段：比如玻璃被误判成塑料，
    往往意味着两类在“透明+高光”纹理上高度相似。
    """
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        return
    sel = wrong[:n_show]
    cols = 4
    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.1 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, i in zip(axes, sel):
        x, y = dataset[i]
        img = (x * torch.tensor(IMAGENET_STD).view(3, 1, 1)
               + torch.tensor(IMAGENET_MEAN).view(3, 1, 1)).clamp(0, 1)
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(f"真实：{CLASS_NAMES_ZH[CLASS_NAMES_EN[y_true[i]]]}\n"
                     f"预测：{CLASS_NAMES_ZH[CLASS_NAMES_EN[y_pred[i]]]}"
                     f" ({y_prob[i][y_pred[i]]*100:.1f}%)", fontsize=9, color="#C00")
        ax.axis("off")
    for ax in axes[len(sel):]:
        ax.axis("off")
    fig.suptitle(f"测试集错误样本（共 {len(wrong)} 张，展示前 {len(sel)} 张）", fontsize=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_gradcam(model, model_name: str, dataset, y_true, y_pred, device,
                 save_path: str, n_each: int = 3) -> None:
    """画 Grad-CAM：上面一行是判对的样本，下面一行是判错的样本。

    注意：这里**不能**用 @torch.no_grad() 装饰，因为 Grad-CAM 需要对
    目标类别的分数做一次反向传播才能拿到梯度。
    """
    model.eval()
    layer = get_target_layer(model, model_name)
    cam_gen = GradCAM(model, layer)

    correct = [i for i in range(len(y_true)) if y_true[i] == y_pred[i]][:n_each]
    wrong = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]][:n_each]
    picks = correct + wrong
    if not picks:
        cam_gen.remove()
        return

    fig, axes = plt.subplots(2, len(picks), figsize=(2.9 * len(picks), 6.4))
    axes = np.atleast_2d(axes)
    for k, i in enumerate(picks):
        x, y = dataset[i]
        xb = x.unsqueeze(0).to(device)
        cam, pred = cam_gen(xb)                       # 注意：这里会做一次反向传播
        axes[0, k].imshow((x * torch.tensor(IMAGENET_STD).view(3, 1, 1)
                           + torch.tensor(IMAGENET_MEAN).view(3, 1, 1)).clamp(0, 1)
                          .permute(1, 2, 0).numpy())
        axes[0, k].set_title(f"真实：{CLASS_NAMES_ZH[CLASS_NAMES_EN[y_true[i]]]}", fontsize=8)
        axes[0, k].axis("off")
        axes[1, k].imshow(overlay_cam(x, cam))
        ok = "√" if pred == y_true[i] else "×"
        axes[1, k].set_title(f"{ok} 预测：{CLASS_NAMES_ZH[CLASS_NAMES_EN[pred]]}", fontsize=8)
        axes[1, k].axis("off")
    fig.suptitle("Grad-CAM：模型决策时关注的位置（上：原图，下：热力图叠加）", fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    cam_gen.remove()


def plot_robustness(results: dict, save_path: str) -> None:
    """画鲁棒性柱状图：干净测试集 vs 4 种扰动测试集的准确率/F1。"""
    names = list(results.keys())
    acc = [results[n]["accuracy"] * 100 for n in names]
    f1 = [results[n]["f1_macro"] * 100 for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.6, 4.3))
    b1 = ax.bar(x - 0.2, acc, 0.4, label="准确率", color="#4C78A8", edgecolor="black", lw=0.4)
    b2 = ax.bar(x + 0.2, f1, 0.4, label="宏 F1", color="#F58518", edgecolor="black", lw=0.4)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                    f"{b.get_height():.1f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("百分比 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("鲁棒性评测：不同光照/清晰度扰动下的表现")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)


# ==================================================================
# 四、主评测流程
# ==================================================================
def evaluate_run(exp_name: str = "P0_gbnet18p", do_gradcam: bool = True,
                 do_tta: bool = True) -> dict:
    """对一个实验做完整评测并出图，返回全部指标。

    Parameters
    ----------
    exp_name   : 实验结果目录名
    do_gradcam : 是否生成 Grad-CAM 图
    do_tta     : 是否额外做测试时增强（TTA）评测。TTA 不改变模型，
                 只是把多个等价视图的预测概率平均，通常 +1~2 个点。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed()
    model, cfg, ckpt = load_run(exp_name, device)
    out_dir = os.path.join(RESULT_DIR, exp_name)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    size = cfg["size"]
    ds = build_datasets(size, aug="none")
    test_loader = build_eval_loader(ds["test"], batch_size=cfg["batch"] * 2, num_workers=0)
    criterion = build_criterion("ce", 0.0)

    print(f"[评测] {exp_name} 模型={cfg['model']} 输入={size}")
    res = evaluate(model, test_loader, criterion, device)
    m = compute_metrics(res["y_true"], res["y_pred"])
    print(f"  测试集 Accuracy={m['accuracy']:.4f}  P={m['precision_macro']:.4f}  "
          f"R={m['recall_macro']:.4f}  F1={m['f1_macro']:.4f}")

    # ---------------- 测试时增强（TTA） ----------------
    m_tta = None
    if do_tta:
        res_tta = evaluate_tta(model, test_loader, device, scales=(1.0, 1.15), use_flip=True)
        m_tta = compute_metrics(res_tta["y_true"], res_tta["y_pred"])
        print(f"  +TTA   Accuracy={m_tta['accuracy']:.4f}  "
              f"F1={m_tta['f1_macro']:.4f}  "
              f"（相对无 TTA {m_tta['accuracy']*100 - m['accuracy']*100:+.2f} 个百分点）")

    # ---------------- 鲁棒性 ----------------
    rob = {"clean": m}
    pert_loaders = build_perturbed_loaders(size, batch_size=cfg["batch"] * 2, num_workers=0)
    for pname, loader in pert_loaders.items():
        r = evaluate(model, loader, criterion, device)
        pm = compute_metrics(r["y_true"], r["y_pred"])
        rob[pname] = pm
        print(f"  扰动 {pname:<12s} Acc={pm['accuracy']:.4f} F1={pm['f1_macro']:.4f}")

    # ---------------- 出图 ----------------
    hist = os.path.join(out_dir, "history.csv")
    if os.path.exists(hist):
        plot_training_curves(hist, os.path.join(fig_dir, "curves.png"))
    plot_confusion_matrix(np.array(m["confusion_matrix"]),
                          os.path.join(fig_dir, "confusion_matrix.png"),
                          title=f"{exp_name} 混淆矩阵（测试集 n={len(res['y_true'])}）")
    plot_per_class(m["per_class"], os.path.join(fig_dir, "per_class.png"))
    plot_error_samples(model, ds["test"], res["y_true"], res["y_pred"], res["y_prob"],
                       device, os.path.join(fig_dir, "error_samples.png"))
    plot_robustness(rob, os.path.join(fig_dir, "robustness.png"))
    if do_gradcam:
        try:
            plot_gradcam(model, cfg["model"], ds["test"], res["y_true"], res["y_pred"],
                         device, os.path.join(fig_dir, "gradcam.png"))
            print("  Grad-CAM 已保存")
        except Exception as e:
            print(f"  [跳过 Grad-CAM] {type(e).__name__}: {e}")

    # ---------------- 落盘 ----------------
    out = {
        "exp_name": exp_name,
        "model": cfg["model"],
        "test": m,
        "test_tta": m_tta,
        "robustness": {k: {"accuracy": v["accuracy"], "f1_macro": v["f1_macro"],
                           "precision_macro": v["precision_macro"],
                           "recall_macro": v["recall_macro"]}
                       for k, v in rob.items()},
        "figures": sorted(os.listdir(fig_dir)),
    }
    with open(os.path.join(out_dir, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[输出] {out_dir}/eval.json 与 {len(out['figures'])} 张图")
    return out


def main():
    p = argparse.ArgumentParser(description="评测与出图")
    p.add_argument("--exp_name", type=str, default="P0_gbnet18p")
    p.add_argument("--no_gradcam", action="store_true")
    p.add_argument("--no_tta", action="store_true", help="关闭测试时增强")
    a = p.parse_args()
    evaluate_run(a.exp_name, do_gradcam=not a.no_gradcam, do_tta=not a.no_tta)


if __name__ == "__main__":
    main()
