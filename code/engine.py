# -*- coding: utf-8 -*-
"""
engine.py
====================================================================
功能：
    训练与评测的“引擎层”，不含任何实验配置。包含：
      1. 损失函数：交叉熵（可选标签平滑 / 类别权重）、Focal Loss
      2. 优化器与学习率调度器的构造
      3. 单轮训练 train_one_epoch / 完整评测 evaluate
      4. 指标计算 compute_metrics（准确率、精确率、召回率、F1、混淆矩阵）
      5. 早停 EarlyStopping

损失函数说明（课程要求“明确标注损失函数类型及计算过程”）：
    * CrossEntropyLoss
        L = - (1/N) * Σ_i Σ_c  y_ic * log( softmax(z_i)_c )
      其中 z_i 是第 i 个样本的 logits 向量，y_ic 是 one-hot 标签。
      本项目的增强版：标签平滑（label smoothing）把
          y_ic = 1 - ε  (正确类),  ε / (K-1)  (其它类)
      避免模型对单一类别过度自信，抑制过拟合。
    * FocalLoss（实验 T5 用）
        L = - (1/N) * Σ_i α_c * (1 - p_ic)^γ * log(p_ic)
      γ>0 时，容易样本(p 接近 1)的损失被大幅压低，训练更关注难样本，
      常用于类别不平衡场景。
====================================================================
"""

import copy
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from config import CLASS_NAMES_EN


# ==================================================================
# 一、损失函数
# ==================================================================
class FocalLoss(nn.Module):
    """Focal Loss：处理类别不平衡/难样本。

    Parameters
    ----------
    gamma    : 聚焦参数 γ，越大越忽略容易样本（论文推荐 2.0）
    alpha    : 类别权重（Tensor, 长度=类别数），None 表示不加权
    reduction: "mean" | "sum"
    """

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor = None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # log_softmax 数值更稳定；再取 exp 得到概率
        log_prob = F.log_softmax(logits, dim=1)
        prob = log_prob.exp()
        # 取出每个样本“正确类别”的 log 概率
        log_pt = log_prob.gather(1, target.view(-1, 1)).squeeze(1)
        pt = prob.gather(1, target.view(-1, 1)).squeeze(1)
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[target]
        return loss.mean() if self.reduction == "mean" else loss.sum()


def build_criterion(name: str = "ce", label_smoothing: float = 0.1,
                    class_weights: torch.Tensor = None, gamma: float = 2.0) -> nn.Module:
    """按名字构造损失函数。

    Parameters
    ----------
    name            : "ce"（交叉熵）| "focal"
    label_smoothing : 标签平滑系数 ε（仅交叉熵有效）
    class_weights   : 类别权重，None 表示不加权
    gamma           : Focal Loss 的 γ
    """
    name = name.lower()
    if name == "ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(gamma=gamma, alpha=class_weights)
    raise ValueError(f"不支持的损失函数：{name}")


# ==================================================================
# 二、优化器与学习率调度
# ==================================================================
def build_optimizer(model: nn.Module, name: str = "adamw", lr: float = 3e-4,
                    weight_decay: float = 1e-4, momentum: float = 0.9) -> torch.optim.Optimizer:
    """构造优化器。

    各优化器的特点（写进文档的对比依据）：
        SGD      : L = lr*g + momentum*v - wd*w，泛化好但收敛慢、对 lr 敏感
        Adam     : 一阶+二阶矩自适应，收敛快；L2 正则与自适应学习率耦合
        AdamW    : 把权重衰减从梯度里解耦出来（w * (1 - lr*wd)），
                   正则效果更“纯粹”，是当前小数据集微调/从零训练的主流选择
    """
    params = [p for p in model.parameters() if p.requires_grad]
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum,
                               weight_decay=weight_decay, nesterov=True)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"不支持的优化器：{name}")


def build_scheduler(optimizer: torch.optim.Optimizer, name: str = "cosine",
                    epochs: int = 30, warmup_epochs: int = 3):
    """构造学习率调度器。

    Parameters
    ----------
    name          : "cosine"（余弦退火，含线性 warmup）| "step"（阶梯衰减）| "none"（恒定）
    epochs        : 总 epoch 数（余弦退火需要知道总步数）
    warmup_epochs : 前几个 epoch 线性热身（从 lr*0.1 升到 lr）

    Returns
    -------
    scheduler : 每 epoch 调用一次 .step() 的调度器；"none" 返回 None
    """
    name = name.lower()
    if name == "cosine":
        # LambdaLR：用一个函数直接给出“学习率倍率”
        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:                       # 线性 warmup
                return 0.1 + 0.9 * (epoch + 1) / max(1, warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
            return 0.5 * (1 + np.cos(np.pi * progress))     # 余弦退火到 0
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if name == "step":
        # 每 10 个 epoch 学习率乘 0.3
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.3)
    if name == "none":
        return None
    raise ValueError(f"不支持的调度器：{name}")


# ==================================================================
# 三、训练 / 评测
# ==================================================================
class AverageMeter:
    """累计平均值统计器（损失、准确率都用它）。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count else 0.0


def mixup_cutmix_batch(x: torch.Tensor, y: torch.Tensor,
                       mixup_alpha: float = 0.0, cutmix_alpha: float = 0.0,
                       prob: float = 0.5):
    """对一个 batch 施加 Mixup 或 CutMix，返回 (混合后的 x, y_a, y_b, lam)。

    原理：
        Mixup  : x' = λ·x_i + (1−λ)·x_j，         λ ~ Beta(α, α)
                 loss = λ·CE(y_i) + (1−λ)·CE(y_j)
        CutMix : 把 x_j 的一个随机矩形块贴到 x_i 上，面积比例 (1−λ)，
                 λ 同样来自 Beta(α, α)；标签按面积比例混合。
    两者都是“样本级正则”：强制模型在两张图之间做线性插值式的预测，
    对小数据集（本项目训练集仅 1678 张）通常能带来 1~2 个点的提升。

    Parameters
    ----------
    mixup_alpha  : Mixup 的 α，0 表示不启用
    cutmix_alpha : CutMix 的 α，0 表示不启用
    prob         : 每个 batch 有多大概率做混合（不做时 lam=1，等价于普通训练）

    Returns
    -------
    x, y_a, y_b, lam : lam==1 表示没有混合，此时 y_a == y_b == 原标签
    """
    if mixup_alpha <= 0 and cutmix_alpha <= 0:
        return x, y, y, 1.0
    if torch.rand(1).item() > prob:
        return x, y, y, 1.0

    batch_size, _, h, w = x.shape
    perm = torch.randperm(batch_size, device=x.device)
    y_a, y_b = y, y[perm]

    use_cutmix = (cutmix_alpha > 0) and (mixup_alpha <= 0 or torch.rand(1).item() < 0.5)
    if use_cutmix:
        lam = float(torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample())
        ratio = (1 - lam) ** 0.5                      # 裁剪框边长占原图的比例
        cut_h, cut_w = int(h * ratio), int(w * ratio)
        cy = int(torch.randint(0, h, (1,)).item())
        cx = int(torch.randint(0, w, (1,)).item())
        y1, y2 = max(0, cy - cut_h // 2), min(h, cy + cut_h // 2)
        x1, x2 = max(0, cx - cut_w // 2), min(w, cx + cut_w // 2)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        # 用实际粘贴面积回算 λ，保证标签与图像严格一致
        lam = 1 - ((y2 - y1) * (x2 - x1) / (h * w))
    else:
        lam = float(torch.distributions.Beta(mixup_alpha, mixup_alpha).sample())
        x = lam * x + (1 - lam) * x[perm]
    return x, y_a, y_b, lam


class ModelEMA:
    """权重的指数滑动平均（Exponential Moving Average）。

    做法：维护一份模型权重的滑动平均 w_ema ← d·w_ema + (1−d)·w，
    d 通常取 0.999 左右。它相当于“把训练轨迹上最近若干步的权重做平均”，
    能抹平随机批次的抖动，通常在预训练微调时带来 0.3~1 个点的稳定提升。

    用法：
        ema = ModelEMA(model)
        每个 step/batch 后：   ema.update(model)
        需要评测时：           ema.apply_shadow(model)  -> 用均值权重评测 -> ema.restore(model)
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, ramp_steps: int = 200):
        """初始化滑动平均。

        Parameters
        ----------
        decay      : 目标衰减率（通常 0.999）
        ramp_steps : 预热步数。训练刚开始时用较小的 decay，让 EMA 快速跟上模型，
                     否则“随机初始化的分类头”会在 EMA 里残留很久
                     （例如 650 步 × 0.999 时初始值还占一半以上），
                     导致早期验证指标虚低。
        """
        self.decay = decay
        self.ramp_steps = ramp_steps
        self.updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if torch.is_floating_point(v)}
        self.backup = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """用当前模型权重更新滑动平均（带 warmup ramp）。"""
        self.updates += 1
        # ramp：从较小的衰减率逐步升到目标值，等价于“早期紧跟、后期平滑”
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        for k, v in model.state_dict().items():
            if k not in self.shadow:
                continue
            self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module) -> None:
        """把均值权重复制进模型（同时备份原权重）。"""
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.backup[k] = v.detach().clone()
                v.copy_(self.shadow[k])

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        """恢复被 apply_shadow 覆盖掉的原权重。"""
        for k, v in model.state_dict().items():
            if k in self.backup:
                v.copy_(self.backup[k])
        self.backup = {}


def train_one_epoch(model: nn.Module, loader, criterion: nn.Module,
                    optimizer: torch.optim.Optimizer, scaler, device: torch.device,
                    grad_clip: float = 0.0, mixup_alpha: float = 0.0,
                    cutmix_alpha: float = 0.0, ema: "ModelEMA" = None) -> dict:
    """训练一个 epoch，返回 {"loss":..., "acc":..., "lr":..., "sec":...}。

    关键步骤：
        1. 前向（AMP 混合精度）-> 2. 计算损失 -> 3. 反向传播
        -> 4. 梯度裁剪(可选) -> 5. 参数更新 -> 6. 清零梯度 -> 7. 更新 EMA
    注意顺序：scaler.unscale_ 之后再裁剪，否则裁剪的是缩放后的梯度。

    若启用 Mixup/CutMix，损失变成两部分的加权和：
        loss = λ·CE(pred, y_a) + (1−λ)·CE(pred, y_b)
    此时打印的 train_acc 是“按权重折算”的准确率，仅用于观察趋势。
    """
    model.train()
    loss_m, acc_m = AverageMeter(), AverageMeter()
    t0 = time.time()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        # 样本级正则（不做混合时 lam=1，退化为普通训练）
        x_mix, y_a, y_b, lam = mixup_cutmix_batch(x, y, mixup_alpha, cutmix_alpha)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x_mix)
            if lam == 1.0:
                loss = criterion(logits, y_a)
            else:
                loss = lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)                      # 还原真实梯度尺度
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        if ema is not None:
            ema.update(model)

        bs = x.size(0)
        with torch.no_grad():
            pred = logits.argmax(1)
            if lam == 1.0:
                acc = (pred == y_a).float().mean().item()
            else:   # 混合样本按 λ 折算正确率
                acc = (lam * (pred == y_a).float() + (1 - lam) * (pred == y_b).float()).mean().item()
        loss_m.update(loss.item(), bs)
        acc_m.update(acc, bs)

    return {"loss": loss_m.avg, "acc": acc_m.avg,
            "lr": optimizer.param_groups[0]["lr"], "sec": time.time() - t0}


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion: nn.Module,
             device: torch.device) -> dict:
    """在给定数据集上评测，返回损失、准确率以及全部预测（供进一步算指标）。

    Returns
    -------
    dict : {"loss", "acc", "y_true"(np.ndarray), "y_pred"(np.ndarray), "y_prob"(np.ndarray)}
    """
    model.eval()
    loss_m = AverageMeter()
    ys, ps, probs = [], [], []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y) if criterion is not None else torch.tensor(0.0)
        prob = torch.softmax(logits.float(), dim=1)
        pred = prob.argmax(1)

        loss_m.update(loss.item() if criterion is not None else 0.0, x.size(0))
        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
        probs.append(prob.cpu().numpy())

    y_true = np.concatenate(ys) if ys else np.array([])
    y_pred = np.concatenate(ps) if ps else np.array([])
    y_prob = np.concatenate(probs) if probs else np.zeros((0, 0))
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    return {"loss": loss_m.avg, "acc": acc,
            "y_true": y_true, "y_pred": y_pred, "y_prob": y_prob}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    class_names=None) -> dict:
    """计算分类任务的完整指标集合。

    指标定义（多分类，按“一类对其余”宏平均）：
        准确率 Accuracy = 预测正确数 / 总数
        精确率 Precision_c = TP_c / (TP_c + FP_c)   —— “判成 c 的里面有多少真的是 c”
        召回率 Recall_c    = TP_c / (TP_c + FN_c)   —— “真正的 c 有多少被找出来”
        F1_c              = 2*P_c*R_c / (P_c + R_c)
        macro 平均        = 各类别指标直接平均（对少数类敏感）
        weighted 平均     = 按各类样本数加权平均（反映整体表现）
    """
    class_names = class_names or CLASS_NAMES_EN
    labels = list(range(len(class_names)))
    P, R, F1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(np.mean(P)),
        "recall_macro": float(np.mean(R)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "support": {class_names[i]: int(support[i]) for i in range(len(class_names))},
    }
    for i, c in enumerate(class_names):
        out["per_class"][c] = {
            "precision": float(P[i]), "recall": float(R[i]),
            "f1": float(F1[i]), "support": int(support[i]),
        }
    return out


# ==================================================================
# 四、早停
# ==================================================================
class EarlyStopping:
    """验证指标不再提升时提前停止训练，并保存最好的一版权重。

    Parameters
    ----------
    patience : 连续多少个 epoch 没提升就停
    min_delta: 视为“提升”的最小幅度
    mode     : "max"（指标越大越好，如 F1）| "min"（损失）
    """

    def __init__(self, patience: int = 12, min_delta: float = 1e-4, mode: str = "max"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = -np.inf if mode == "max" else np.inf
        self.best_epoch = -1
        self.counter = 0
        self.stop = False
        self.best_state = None

    def step(self, value: float, model: nn.Module, epoch: int) -> bool:
        """返回 True 表示当前是历史最好，需要保存。"""
        improved = (value > self.best + self.min_delta) if self.mode == "max" \
            else (value < self.best - self.min_delta)
        if improved:
            self.best = value
            self.best_epoch = epoch
            self.counter = 0
            # 深拷贝权重到 CPU，占用小且不受后续训练影响
            self.best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.stop = True
        return False
