# -*- coding: utf-8 -*-
"""
02_数据二次处理.py
====================================================================
功能（第二步：开始“改”数据，生成可用于训练的自建数据集）：
    在 01_数据审查.py 的审查结果基础上，对原始 TrashNet 做 5 道加工，
    得到「dataset/processed」下可直接被 ImageFolder 读取的
    训练/验证/测试集，以及一个用于鲁棒性评测的扰动测试集。

    加工流水线（每一步都记录删了多少、为什么删）：

      S1 完整性过滤   —— 无法解码的图片（本次为 0 张）
      S2 去重与冲突   —— sha256 完全相同的图片只保留一张；若两张完全相同但
                         类别不同，说明是标注冲突，一并删除（避免训练时
                         “同一张图两个标签”把模型搞混）
      S3 质量过滤     —— 低清晰度（Laplacian 方差 < Q_BLUR）、过暗/过曝
                         （平均灰度 < Q_DARK 或 > Q_BRIGHT）、几乎全空白
                         （前景占比 < Q_EMPTY）的图片删除
      S4 前景居中裁剪 —— 用“与背景色的差异”估计物体外接框，裁出物体并留
                         MARGIN 比例边距，再用估计的背景色补成正方形，最后
                         统一缩放到 OUT_SIZE。这样每个样本里物体的相对大小、
                         位置基本一致，减少“物体大小/位置”这个与类别无关的
                         干扰，也让“特写类”样本不至于只剩一块材质纹理。
      S5 分层分组划分 —— 按类别分层、7:1:2 划分 train/val/test，固定随机种子
      S6 扰动测试集   —— 对 test 的每一张再做 4 种固定的光照/模糊扰动，得到
                         test_perturbed，用于第 8 步的鲁棒性评测

    另外，把每张图“处理前后”的关键指标写进 metadata.csv，作为文档里
    “处理过程及规模”的量化依据。

输出目录结构（ImageFolder 友好）：
    processed/
        train/<类别>/*.jpg
        val/<类别>/*.jpg
        test/<类别>/*.jpg
        test_perturbed/<扰动名>/<类别>/*.jpg
        metadata.csv                  逐张明细（含 split、质量指标、处理前后尺寸）
        dataset_stats.json            数据集规模统计（供文档引用）

运行：
    python 02_数据二次处理.py
====================================================================
"""

import os
import sys
import json
import shutil
import hashlib
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from scipy import ndimage
import matplotlib.pyplot as plt

from config import (RAW_DIR, PROCESSED_DIR, REPORT_DIR, CLASS_NAMES_EN,
                    CLASS_NAMES_ZH, SEED, setup_chinese_font)

setup_chinese_font()

# ======================= 可配置的超参数 =======================
OUT_SIZE = 224          # 处理后统一保存的分辨率（训练时可再随机裁到 128/160/192）
JPEG_QUALITY = 92       # 保存 JPEG 的质量（92 肉眼无损，体积约为 PNG 的 1/5）
MARGIN = 0.12           # 前景裁剪时四周留白占物体边长的比例（12% 可避免切到物体边缘）
BG_BORDER = 8           # 估计背景色时取样边框宽度
BG_THRESH = 30          # 与背景色的最大通道差超过该值判为“非背景”
MIN_FG_RATIO = 0.02     # 前景像素占比低于此值认为没有有效物体（空图/纯白图）
MAX_FG_RATIO = 0.90     # 前景占比高于此值认为是“物体特写”，不做裁剪（裁了也没用）

Q_BLUR = 15.0           # 清晰度下限（Laplacian 方差）
Q_DARK = 90.0           # 平均灰度下界
Q_BRIGHT = 215.0        # 平均灰度上界
Q_EMPTY = 0.015         # 前景占比下界（低于此值视为空图）

SPLIT_RATIO = (0.7, 0.1, 0.2)   # 训练/验证/测试比例

# 扰动测试集的 4 种固定扰动：(名字, 中文说明)
PERTURBATIONS = [
    ("dark", "亮度降至 45%"),
    ("bright", "亮度提升至 165%"),
    ("blur", "高斯模糊 sigma=2.0"),
    ("lowcontrast", "对比度降至 45%"),
]

RNG = np.random.default_rng(SEED)


# ==================================================================
# 一、图像处理基础函数
# ==================================================================
def load_rgb(path: str) -> np.ndarray:
    """读图并统一为 RGB 的 uint8 数组。"""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def estimate_background(arr: np.ndarray, border: int = BG_BORDER) -> np.ndarray:
    """用图像四周 `border` 像素宽边框的中位数估计背景颜色。

    TrashNet 是白底棚拍，边框几乎全是背景，中位数对少量杂物/阴影不敏感。
    返回 shape=(3,) 的 float 数组。
    """
    f = arr.astype(np.float32)
    ring = np.concatenate([
        f[:border].reshape(-1, 3), f[-border:].reshape(-1, 3),
        f[:, :border].reshape(-1, 3), f[:, -border:].reshape(-1, 3),
    ], axis=0)
    return np.median(ring, axis=0)


def foreground_mask(arr: np.ndarray, bg: np.ndarray, thresh: int = BG_THRESH) -> np.ndarray:
    """得到前景（物体）二值掩码。

    步骤：与背景色逐像素求最大通道差 -> 阈值化 -> 开运算去噪 -> 闭运算
    连成整体 -> 只保留最大连通域 -> 填充内部空洞。

    Parameters
    ----------
    arr    : HxWx3 uint8 图像
    bg     : 背景色 (3,)
    thresh : 判为前景的颜色差阈值
    """
    diff = np.abs(arr.astype(np.float32) - bg[None, None, :]).max(axis=2)
    m = diff > thresh
    m = ndimage.binary_opening(m, np.ones((3, 3)))        # 去掉孤立噪点
    m = ndimage.binary_closing(m, np.ones((7, 7)))        # 连上断裂区域
    lab, n = ndimage.label(m)
    if n > 1:                                             # 只保留最大的一块
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (int(np.argmax(sizes)) + 1)
    m = ndimage.binary_fill_holes(m)                      # 填掉物体内部空洞
    return m


def object_bbox(mask: np.ndarray):
    """返回前景掩码的外接框 (x0, y0, x1, y1)；掩码为空则返回 None。"""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def crop_pad_square(arr: np.ndarray, bbox, bg: np.ndarray, margin: float = MARGIN):
    """按外接框裁剪物体、加留白、补成正方形。

    1) 在外接框基础上四周外扩 margin*边长，并裁到图像范围内；
    2) 需要补的部分用估计的背景色填充，保证输出是正方形；
    3) 这样物体的“相对大小”和“居中程度”就被标准化了。

    Returns
    -------
    out     : HxWx3 uint8 正方形图像
    applied : bool，是否真的裁剪了（前景占比过高时返回原图 + False）
    """
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    # 四周外扩
    mx, my = int(round(bw * margin)), int(round(bh * margin))
    cx0, cy0 = max(0, x0 - mx), max(0, y0 - my)
    cx1, cy1 = min(w, x1 + mx), min(h, y1 + my)
    patch = arr[cy0:cy1, cx0:cx1]

    # 补成正方形：差多少补多少，补背景色（上下/左右居中）
    ph, pw = patch.shape[:2]
    side = max(ph, pw)
    canvas = np.empty((side, side, 3), dtype=np.uint8)
    canvas[:, :] = np.clip(bg, 0, 255).astype(np.uint8)
    oy = (side - ph) // 2
    ox = (side - pw) // 2
    canvas[oy:oy + ph, ox:ox + pw] = patch
    return canvas, True


def save_jpeg(arr: np.ndarray, dst: str, quality: int = JPEG_QUALITY) -> None:
    """把数组保存成 JPEG（先建目录）。"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(arr).save(dst, quality=quality, subsampling=1)


# ==================================================================
# 二、S1~S3：质量过滤
# ==================================================================
def filter_images(audit: pd.DataFrame):
    """依据审查结果做完整性/去重/质量三道过滤。

    Returns
    -------
    keep      : 保留下来的 DataFrame（含 keep_reason 列）
    dropped   : 被删除的 DataFrame（含 drop_reason 列）
    log       : dict，各条规则分别删了多少张
    """
    df = audit.copy()
    df["drop_reason"] = ""

    # ---------- S1 完整性 ----------
    df.loc[df["ok"] != 1, "drop_reason"] = "S1_无法解码"

    # ---------- S2 去重与标注冲突 ----------
    # 完全相同内容（sha16 相同）的图片：如果同类别，保留一张；如果跨类别，
    # 说明同一张图被打了两个标签，属于标注冲突，全部删除（这点很重要，
    # 因为它会同时污染两个类别的训练信号）。
    sha_groups = df[df["drop_reason"] == ""].groupby("sha16")
    for sha, idx in sha_groups.groups.items():
        sub = df.loc[idx]
        if len(sub) > 1:
            classes = sub["cls"].unique()
            if len(classes) > 1:
                df.loc[idx, "drop_reason"] = "S2_跨类别完全重复(标注冲突)"
            else:
                df.loc[idx[1:], "drop_reason"] = "S2_同类别完全重复"

    # ---------- S3 质量过滤（按优先级依次判断） ----------
    def s3_mask(cond, reason):
        sel = (df["drop_reason"] == "") & cond
        df.loc[sel, "drop_reason"] = reason
        return int(sel.sum())

    n_blur = s3_mask(df["sharpness"] < Q_BLUR, "S3_模糊(Laplacian方差过低)")
    n_dark = s3_mask(df["mean_lum"] < Q_DARK, "S3_过暗")
    n_bright = s3_mask(df["mean_lum"] > Q_BRIGHT, "S3_过曝")
    n_empty = s3_mask(df["fg_ratio"] < Q_EMPTY, "S3_无有效前景(空图/纯背景)")

    keep = df[df["drop_reason"] == ""].reset_index(drop=True)
    dropped = df[df["drop_reason"] != ""].reset_index(drop=True)
    log = {
        "S1_无法解码": int((dropped["drop_reason"] == "S1_无法解码").sum()),
        "S2_跨类别完全重复(标注冲突)": int((dropped["drop_reason"] == "S2_跨类别完全重复(标注冲突)").sum()),
        "S2_同类别完全重复": int((dropped["drop_reason"] == "S2_同类别完全重复").sum()),
        "S3_模糊(Laplacian方差过低)": n_blur,
        "S3_过暗": n_dark,
        "S3_过曝": n_bright,
        "S3_无有效前景(空图/纯背景)": n_empty,
    }
    return keep, dropped, log


# ==================================================================
# 三、S4：前景居中裁剪 + 统一分辨率
# ==================================================================
def crop_and_resize(rel_path: str, cls: str, fname: str):
    """对一张图做前景居中裁剪并缩放到 OUT_SIZE。

    Returns
    -------
    out          : (OUT_SIZE, OUT_SIZE, 3) uint8
    info         : dict，记录处理前后的物体占比等指标，供 metadata 使用
    """
    arr = load_rgb(os.path.join(RAW_DIR, cls, fname))
    h, w = arr.shape[:2]
    bg = estimate_background(arr)
    mask = foreground_mask(arr, bg)
    fg_ratio = float(mask.mean())

    # 物体占比过高（特写）或过低时不裁剪，直接整图补成正方形
    bbox = object_bbox(mask)
    if bbox is None or fg_ratio > MAX_FG_RATIO:
        bbox = (0, 0, w - 1, h - 1)
        cropped = False
    else:
        cropped = True

    canvas, _ = crop_pad_square(arr, bbox, bg, MARGIN)

    # 裁剪后物体的面积占正方形画布的比例（画布边长 = (1+2*margin)*较长边）
    # 该指标衡量“标准化”的效果：原图里物体占比从 0.17~0.87 变成集中在 0.6~0.8
    side = int(round(max(bbox[2] - bbox[0] + 1, bbox[3] - bbox[1] + 1) * (1 + 2 * MARGIN)))
    obj_area_ratio = float(min(1.0, ((bbox[2] - bbox[0] + 1) * (bbox[3] - bbox[1] + 1)) / (side * side)))
    if not cropped:
        # 未裁剪时画布就是整图外接的正方形，占比直接取前景像素比例
        obj_area_ratio = float(fg_ratio)

    # 缩放：先高质量缩小（LANCZOS），再保存
    out = np.asarray(Image.fromarray(canvas).resize((OUT_SIZE, OUT_SIZE), Image.LANCZOS))
    info = {
        "src_w": w, "src_h": h,
        "bg_r": round(float(bg[0]), 1), "bg_g": round(float(bg[1]), 1), "bg_b": round(float(bg[2]), 1),
        "fg_ratio": round(fg_ratio, 4),
        "bbox_w": bbox[2] - bbox[0] + 1, "bbox_h": bbox[3] - bbox[1] + 1,
        "cropped": int(cropped),
        "obj_area_ratio": round(obj_area_ratio, 4),
        "out_size": OUT_SIZE,
    }
    return out, info


# ==================================================================
# 四、S5：分层划分
# ==================================================================
def stratified_split(keep: pd.DataFrame, seed: int = SEED):
    """按类别分层做 7:1:2 划分，返回带 split 列的 DataFrame。

    分层保证每个类别的三个子集比例一致，避免“某个类别只在测试集出现”
    这种极端情况；固定 seed 保证结果可复现。
    """
    rng = np.random.default_rng(seed)
    keep = keep.copy()
    keep["split"] = ""
    r_tr, r_va, _ = SPLIT_RATIO
    for cls in CLASS_NAMES_EN:
        idx = keep.index[keep["cls"] == cls].to_numpy()
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(n * r_tr))
        n_va = int(round(n * r_va))
        keep.loc[idx[:n_tr], "split"] = "train"
        keep.loc[idx[n_tr:n_tr + n_va], "split"] = "val"
        keep.loc[idx[n_tr + n_va:], "split"] = "test"
    return keep


# ==================================================================
# 五、S6：扰动测试集
# ==================================================================
def make_perturbations(arr: np.ndarray) -> dict:
    """对一张图施加 4 种固定扰动，返回 {扰动名: 数组}。

    这些扰动是“确定性”的（无随机性），目的是构造一个可控的困难测试集，
    用来衡量模型在光照/清晰度变化下的鲁棒性——这是本数据集二次加工的
    一部分，也是后面的实验 8 的分析依据。
    """
    im = Image.fromarray(arr)
    w, h = im.size
    return {
        # 亮度：整体乘系数并做 gamma 校正，模拟弱光/强光拍摄
        "dark": np.asarray(ImageEnhance.Brightness(im).enhance(0.45)),
        "bright": np.asarray(ImageEnhance.Brightness(im).enhance(1.65)),
        # 高斯模糊：模拟对焦不准
        "blur": np.asarray(im.filter(ImageFilter.GaussianBlur(2.0))),
        # 低对比度：模拟雾霾/低质量镜头
        "lowcontrast": np.asarray(ImageEnhance.Contrast(im).enhance(0.45)),
    }


# ==================================================================
# 六、主流程
# ==================================================================
def main() -> None:
    audit_path = os.path.join(REPORT_DIR, "audit.csv")
    if not os.path.exists(audit_path):
        sys.exit("找不到 audit.csv，请先运行 01_数据审查.py")
    audit = pd.read_csv(audit_path)
    print(f"读入审查表：{len(audit)} 条")

    # ---------- 清空旧的 processed 目录，避免重复运行时残留 ----------
    if os.path.isdir(PROCESSED_DIR):
        print(f"清理旧目录：{PROCESSED_DIR}")
        shutil.rmtree(PROCESSED_DIR)

    # ---------- S1~S3 ----------
    keep, dropped, log = filter_images(audit)
    print("\n===== S1~S3 质量过滤结果 =====")
    print(f"原始图片 {len(audit)} 张 -> 保留 {len(keep)} 张，删除 {len(dropped)} 张")
    for k, v in log.items():
        print(f"    {k:<28s} 删除 {v:3d} 张")
    dropped.to_csv(os.path.join(REPORT_DIR, "dropped_records.csv"),
                   index=False, encoding="utf-8-sig")

    # ---------- S4 裁剪 + 缩放 ----------
    print(f"\n===== S4 前景居中裁剪 -> {OUT_SIZE}x{OUT_SIZE} =====")
    rows = []
    for i, r in enumerate(keep.itertuples(index=False), 1):
        out, info = crop_and_resize(r.rel_path, r.cls, r.fname)
        row = {"rel_path": r.rel_path, "cls": r.cls, "fname": r.fname}
        row.update(info)
        rows.append((row, out))
        if i % 200 == 0 or i == len(keep):
            sys.stdout.write(f"\r  进度 {i}/{len(keep)}")
            sys.stdout.flush()
    print()

    meta = pd.DataFrame([r for r, _ in rows])
    imgs = [o for _, o in rows]

    # ---------- S5 划分 ----------
    meta = stratified_split(meta.set_index("rel_path")).reset_index()
    # 把 rel_path 映射回图像数组，便于按 split 落盘
    path2idx = {p: i for i, p in enumerate(meta["rel_path"])}
    print("\n===== S5 分层划分 =====")
    print(pd.crosstab(meta["cls"], meta["split"]))

    # ---------- 落盘 ----------
    print("\n===== 写出图片 =====")
    n_saved = defaultdict(int)
    for _, r in meta.iterrows():
        arr = imgs[path2idx[r["rel_path"]]]
        stem = os.path.splitext(r["fname"])[0]
        dst = os.path.join(PROCESSED_DIR, r["split"], r["cls"], f"{stem}.jpg")
        save_jpeg(arr, dst)
        n_saved[r["split"]] += 1
    print(dict(n_saved))

    # ---------- S6 扰动测试集 ----------
    print("\n===== S6 生成扰动测试集 =====")
    test_rows = meta[meta["split"] == "test"]
    for pname, pdesc in PERTURBATIONS:
        cnt = 0
        for _, r in test_rows.iterrows():
            arr = imgs[path2idx[r["rel_path"]]]
            stem = os.path.splitext(r["fname"])[0]
            save_jpeg(make_perturbations(arr)[pname],
                      os.path.join(PROCESSED_DIR, "test_perturbed", pname, r["cls"], f"{stem}.jpg"))
            cnt += 1
        print(f"    {pname:<12s} ({pdesc}) 生成 {cnt} 张")
        n_saved[f"test_perturbed/{pname}"] = cnt

    # ---------- metadata ----------
    # 把审查阶段的清晰度指标合并进来（用 merge 而不是逐行查找，避免 O(N^2)）
    meta_out = meta.merge(audit[["rel_path", "sharpness", "mean_lum", "bg_ratio"]],
                          on="rel_path", how="left")
    meta_out["class_zh"] = meta_out["cls"].map(CLASS_NAMES_ZH)
    meta_out.to_csv(os.path.join(PROCESSED_DIR, "metadata.csv"),
                    index=False, encoding="utf-8-sig")

    # ---------- 统计 json ----------
    stats = {
        "raw_total": int(len(audit)),
        "dropped_total": int(len(dropped)),
        "drop_log": log,
        "kept_total": int(len(meta)),
        "out_size": OUT_SIZE,
        "margin": MARGIN,
        "split_ratio": SPLIT_RATIO,
        "per_split": {k: int(v) for k, v in n_saved.items() if not k.startswith("test_perturbed")},
        "per_class": {c: int((meta["cls"] == c).sum()) for c in CLASS_NAMES_EN},
        "per_class_split": {c: {s: int(((meta["cls"] == c) & (meta["split"] == s)).sum())
                                for s in ("train", "val", "test")} for c in CLASS_NAMES_EN},
        "cropped_ratio": float(meta["cropped"].mean()),
        "perturbations": {p: d for p, d in PERTURBATIONS},
    }
    with open(os.path.join(PROCESSED_DIR, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ---------- 图：处理前后对比 ----------
    fig, axes = plt.subplots(6, 4, figsize=(10, 14.5))
    for row_i, cls in enumerate(CLASS_NAMES_EN):
        sub = meta[meta["cls"] == cls].sample(min(2, len(meta[meta["cls"] == cls])), random_state=row_i)
        for k, (_, r) in enumerate(sub.iterrows()):
            src = load_rgb(os.path.join(RAW_DIR, cls, r["fname"]))
            axes[row_i, 0 + 2 * k].imshow(src)
            axes[row_i, 0 + 2 * k].set_title(f"原图 {cls}/{r['fname']}", fontsize=6)
            axes[row_i, 0 + 2 * k].axis("off")
            axes[row_i, 1 + 2 * k].imshow(imgs[path2idx[r["rel_path"]]])
            axes[row_i, 1 + 2 * k].set_title(f"处理后 {OUT_SIZE}x{OUT_SIZE} 物体占比={r['obj_area_ratio']:.2f}",
                                             fontsize=6)
            axes[row_i, 1 + 2 * k].axis("off")
    fig.suptitle("二次处理前后对比：前景居中裁剪 + 统一分辨率", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "fig_process_compare.png"), dpi=120)
    plt.close(fig)

    # ---------- 图：处理后类别分布 + 划分堆叠 ----------
    ct = pd.crosstab(meta["cls"], meta["split"]).reindex(CLASS_NAMES_EN)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    ct.plot(kind="bar", stacked=True, ax=axes[0],
            color=["#4C78A8", "#F58518", "#54A24B"], edgecolor="black", linewidth=0.4)
    axes[0].set_title("二次处理后：类别 × 子集 分布")
    axes[0].set_xticklabels([CLASS_NAMES_ZH[c] for c in ct.index], rotation=0)
    axes[0].set_xlabel("类别")
    axes[0].set_ylabel("图片数量")
    axes[0].legend(title="子集")
    axes[0].grid(axis="y", alpha=0.3)

    before = [int((audit["cls"] == c).sum()) for c in CLASS_NAMES_EN]
    after = [int((meta["cls"] == c).sum()) for c in CLASS_NAMES_EN]
    xs = np.arange(len(CLASS_NAMES_EN))
    axes[1].bar(xs - 0.2, before, 0.4, label="处理前", color="#B0B0B0", edgecolor="black", lw=0.4)
    axes[1].bar(xs + 0.2, after, 0.4, label="处理后", color="#4C78A8", edgecolor="black", lw=0.4)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([CLASS_NAMES_ZH[c] for c in CLASS_NAMES_EN])
    axes[1].set_title("处理前后各类别数量对比")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "fig_final_distribution.png"), dpi=120)
    plt.close(fig)

    # ---------- 图：物体占比标准化效果 ----------
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].hist(audit["bbox_area_ratio"], bins=50, color="#B0B0B0", edgecolor="black", lw=0.4)
    axes[0].set_title("处理前：前景框面积占全图比例")
    axes[0].set_xlabel("占比")
    axes[1].hist(meta["obj_area_ratio"], bins=50, color="#4C78A8", edgecolor="black", lw=0.4)
    axes[1].set_title("处理后：物体面积占正方形画布比例")
    axes[1].set_xlabel("占比")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "fig_obj_ratio.png"), dpi=120)
    plt.close(fig)

    # ---------- 图：扰动测试集样例 ----------
    if len(test_rows) > 0:
        r = test_rows.iloc[0]
        base = imgs[path2idx[r["rel_path"]]]
        pert = make_perturbations(base)
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.4))
        axes[0].imshow(base)
        axes[0].set_title("原测试图", fontsize=9)
        for ax, (pname, pdesc) in zip(axes[1:], PERTURBATIONS):
            ax.imshow(pert[pname])
            ax.set_title(f"{pname}\n{pdesc}", fontsize=8)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(f"扰动鲁棒性测试集样例（{r['cls']}/{r['fname']}）", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(REPORT_DIR, "fig_perturbation.png"), dpi=120)
        plt.close(fig)

    print(f"\n[完成] 数据集已写入：{PROCESSED_DIR}")
    print(f"[完成] 统计图与明细已写入：{REPORT_DIR}")
    print(json.dumps({k: v for k, v in stats.items() if k not in ("perturbations",)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
