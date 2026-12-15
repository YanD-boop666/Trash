# -*- coding: utf-8 -*-
"""
01_数据审查.py
====================================================================
功能（第一步：只“看”，不“改”）：
    对下载到的原始 TrashNet 数据逐张体检，产出一张结构化的审查表
    （reports/audit.csv）和若干统计图，为后续“二次处理”提供依据。

具体检查 8 项：
    1. 文件完整性   —— 是否能正常解码（PIL.verify），排除损坏的 JPEG
    2. 图像尺寸     —— 宽、高、长宽比
    3. 精确重复     —— 逐字节哈希（sha256 前 16 位）完全相同的图
    4. 近似重复     —— 感知哈希 dHash(64bit) 汉明距离 <= 5，识别缩放/重编码后的同一张图
    5. 清晰度       —— 灰度图的 Laplacian 方差，越小越模糊（失焦/运动模糊）
    6. 亮度与对比度 —— 平均灰度、灰度标准差
    7. 背景占比     —— 由图像四周边框估计背景色，统计“接近背景色”的像素比例
    8. 前景外接框   —— 前景（非背景）像素的外接矩形；用于后续裁剪，把棚拍白边去掉

为什么要做这一步：
    课程要求数据集必须是“二次处理”的，并且要在文档里说明“处理过程及规模”。
    这一步就是二次处理的事实依据：哪些样本该删、为什么删、删了多少，全部可追溯。

输出：
    reports/audit.csv                    逐张审查明细（2527 行）
    reports/audit_summary.txt            文字版汇总
    reports/fig_class_dist_raw.png       类别分布（处理前）
    reports/fig_size_blur_bg.png         尺寸/清晰度/背景占比分布
    reports/fig_border_background.png    背景色估计示意（说明检测原理）
    reports/fig_grid_raw.png             各类别样例拼图（含 dHash 重复对示意）

运行：
    python 01_数据审查.py
====================================================================
"""

import os
import sys
import hashlib

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
import matplotlib.pyplot as plt

from config import (RAW_DIR, REPORT_DIR, CLASS_NAMES_EN, CLASS_NAMES_ZH,
                    setup_chinese_font)

setup_chinese_font()

IMG_EXTS = (".jpg", ".jpeg", ".png")

# 背景检测超参数（这几个阈值决定了“哪些像素算背景”）
BORDER_WIDTH = 8        # 取样边框的宽度（像素）
BG_DIST_THRESH = 28     # 与背景色的最大通道差超过该值判为前景
MIN_FG_RATIO = 0.008    # 前景像素少于全图 0.8% 时认为“没有明显背景”，框取全图
DHASH_DUP_THRESH = 5    # 汉明距离 <= 5 视为近重复


# ==================================================================
# 基础度量函数
# ==================================================================
def sha16(path: str) -> str:
    """计算文件内容的 sha256，取前 16 位十六进制作为“精确重复”指纹。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 16), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def dhash(img: Image.Image, size: int = 8) -> int:
    """差分感知哈希 dHash。

    做法：转灰度 -> 缩放到 (size+1) x size -> 逐行比较相邻像素灰度大小，
    得到 size*size = 64 bit 的 0/1 串，压成一个 Python int。
    两张图若只是缩放/重新压缩，dHash 的汉明距离会很小。

    Parameters
    ----------
    img  : PIL 图像
    size : 哈希边长，默认 8（即 64 bit）
    """
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()          # 左像素 > 右像素 记为 1
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def hamming_matrix(h: np.ndarray, chunk: int = 512) -> np.ndarray:
    """计算 n 个 64bit 哈希两两之间的汉明距离矩阵（分块以避免大内存）。

    Parameters
    ----------
    h     : shape=(n,) 的 uint64 哈希数组
    chunk : 每次处理的行数

    Returns
    -------
    shape=(n, n) 的 uint8 距离矩阵（对角线为 0）
    """
    # 0~255 的 popcount 查找表，把 64bit 拆成 8 个字节分别查表再求和
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    n = len(h)
    dist = np.zeros((n, n), dtype=np.uint8)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        x = np.bitwise_xor(h[s:e, None], h[None, :])          # 广播得到 (c, n)
        d = np.zeros(x.shape, dtype=np.uint8)
        for shift in range(0, 64, 8):                          # 逐字节查表
            d += table[((x >> shift) & 0xFF).astype(np.uint8)]
        dist[s:e] = d
    return dist


def sharpness(gray: np.ndarray) -> float:
    """清晰度指标：灰度图 Laplacian 响应的方差。

    原理：边缘越多、越锐利，二阶导响应越大；图片模糊时高频被削弱，
    Laplacian 方差显著下降。这是文献中最常用的无参考模糊度量。
    """
    lap = ndimage.laplace(gray.astype(np.float32))
    return float(lap.var())


def background_analysis(rgb: np.ndarray):
    """估计背景色、背景像素占比与前景外接框。

    步骤：
      1) 取图像四周 BORDER_WIDTH 像素宽的边框，用中位数估计背景色（棚拍白底）；
      2) 逐像素计算与背景色的最大通道差，超过 BG_DIST_THRESH 记为前景；
      3) 用形态学膨胀把边缘连成块，再开运算去掉孤立噪点；
      4) 前景像素过少（< MIN_FG_RATIO）说明物体铺满画面或背景不干净，框取全图；
      5) 返回前景像素外接框，供后续裁剪使用。

    Returns
    -------
    bg_color     : (3,) 估计的背景颜色（0~255）
    bg_ratio     : 背景像素占比（0~1）
    bbox         : (x0, y0, x1, y1) 前景外接框，含边界像素
    fg_ratio     : 前景像素占比
    """
    h, w = rgb.shape[:2]
    f = rgb.astype(np.int16)

    # 1) 四周边框取样，估计背景色
    ring = np.concatenate([
        f[:BORDER_WIDTH, :, :].reshape(-1, 3),
        f[-BORDER_WIDTH:, :, :].reshape(-1, 3),
        f[:, :BORDER_WIDTH, :].reshape(-1, 3),
        f[:, -BORDER_WIDTH:, :].reshape(-1, 3),
    ], axis=0)
    bg_color = np.median(ring, axis=0)

    # 2) 与背景色的最大通道差
    diff = np.abs(f - bg_color[None, None, :]).max(axis=2)
    mask = diff > BG_DIST_THRESH

    # 3) 形态学处理：膨胀连接边缘 -> 开运算去噪
    mask = ndimage.binary_dilation(mask, iterations=2)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3)))

    fg_ratio = float(mask.mean())
    bg_ratio = 1.0 - fg_ratio

    # 4) 前景太少则视为“无有效背景”，框取全图
    if fg_ratio < MIN_FG_RATIO:
        return bg_color, bg_ratio, (0, 0, w - 1, h - 1), fg_ratio

    # 5) 外接框
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    bbox = (int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1]))
    return bg_color, bg_ratio, bbox, fg_ratio


# ==================================================================
# 主流程
# ==================================================================
def collect_files():
    """遍历原始数据目录，返回 [(相对路径, 类别名, 绝对路径), ...]。"""
    items = []
    for cls in CLASS_NAMES_EN:
        cls_dir = os.path.join(RAW_DIR, cls)
        if not os.path.isdir(cls_dir):
            print(f"[警告] 缺少类别目录：{cls_dir}")
            continue
        for fn in sorted(os.listdir(cls_dir)):
            if fn.lower().endswith(IMG_EXTS):
                items.append((f"{cls}/{fn}", cls, os.path.join(cls_dir, fn)))
    return items


def audit_one(rel: str, cls: str, path: str) -> dict:
    """对单张图片执行全部 8 项检查，返回一行记录（dict）。"""
    rec = {"rel_path": rel, "cls": cls, "fname": os.path.basename(path),
           "nbytes": os.path.getsize(path), "ok": 0, "error": ""}
    try:
        with Image.open(path) as im:
            im.verify()                     # 第一步：只验证结构完整性，之后必须重新打开
        with Image.open(path) as im:
            im = im.convert("RGB")
            arr = np.asarray(im)
    except Exception as e:                  # 损坏文件
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec

    rec["ok"] = 1
    h, w = arr.shape[:2]
    rec["width"], rec["height"] = w, h
    rec["aspect"] = round(w / h, 4)
    rec["sha16"] = sha16(path)
    rec["dhash"] = dhash(im)

    gray = np.asarray(im.convert("L"), dtype=np.float32)
    rec["sharpness"] = round(sharpness(gray), 3)
    rec["mean_lum"] = round(float(gray.mean()), 3)
    rec["std_lum"] = round(float(gray.std()), 3)

    bg_color, bg_ratio, bbox, fg_ratio = background_analysis(arr)
    rec["bg_r"], rec["bg_g"], rec["bg_b"] = [round(float(v), 1) for v in bg_color]
    rec["bg_ratio"] = round(bg_ratio, 4)
    rec["fg_ratio"] = round(fg_ratio, 4)
    rec["x0"], rec["y0"], rec["x1"], rec["y1"] = bbox
    rec["bbox_w"] = bbox[2] - bbox[0] + 1
    rec["bbox_h"] = bbox[3] - bbox[1] + 1
    # 前景框面积占全图比例：太小说明物体很小，接近 1 说明几乎铺满
    rec["bbox_area_ratio"] = round(rec["bbox_w"] * rec["bbox_h"] / (w * h), 4)
    return rec


def main() -> None:
    items = collect_files()
    print(f"共发现 {len(items)} 张图片，开始逐张体检……")

    rows = []
    for i, (rel, cls, path) in enumerate(items, 1):
        rows.append(audit_one(rel, cls, path))
        if i % 200 == 0 or i == len(items):
            sys.stdout.write(f"\r  进度 {i}/{len(items)}")
            sys.stdout.flush()
    print()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(REPORT_DIR, "audit.csv"), index=False, encoding="utf-8-sig")

    # ---------------- 精确重复 ----------------
    ok = df[df["ok"] == 1].copy()
    dup_sha = ok.groupby("sha16")["rel_path"].apply(list)
    exact_dups = dup_sha[dup_sha.map(len) > 1]
    n_exact_extra = int(exact_dups.map(len).sum() - len(exact_dups))

    # ---------------- 近似重复（dHash） ----------------
    hashes = ok["dhash"].to_numpy(dtype=np.uint64)
    dist = hamming_matrix(hashes)
    iu = np.triu_indices(len(hashes), k=1)
    near_pairs = np.where(dist[iu] <= DHASH_DUP_THRESH)[0]
    pair_i = iu[0][near_pairs]
    pair_j = iu[1][near_pairs]
    pair_dist = dist[iu][near_pairs]
    cross_class = int((ok["cls"].to_numpy()[pair_i] != ok["cls"].to_numpy()[pair_j]).sum())

    # ---------------- 汇总文本 ----------------
    lines = []
    lines.append("=" * 62)
    lines.append("TrashNet 原始数据审查汇总")
    lines.append("=" * 62)
    lines.append(f"图片总数             : {len(df)}")
    lines.append(f"可正常解码           : {int(df['ok'].sum())}")
    lines.append(f"损坏/无法解码        : {len(df) - int(df['ok'].sum())}")
    for _, r in df[df["ok"] == 0].iterrows():
        lines.append(f"    - {r['rel_path']}  ({r['error']})")
    lines.append("")
    lines.append(f"尺寸种类             : {ok[['width','height']].drop_duplicates().shape[0]}")
    for (w, h), g in ok.groupby(["width", "height"]):
        lines.append(f"    {w}x{h}            : {len(g)} 张")
    lines.append("")
    lines.append(f"精确重复组数         : {len(exact_dups)} 组，可删 {n_exact_extra} 张")
    for sha, paths in exact_dups.items():
        lines.append(f"    - group {sha}: " + " | ".join(paths))
    lines.append("")
    lines.append(f"近似重复对(dHash<={DHASH_DUP_THRESH}) : {len(pair_i)} 对，其中跨类别 {cross_class} 对")
    lines.append("")
    lines.append(f"清晰度 Laplacian 方差 : min={ok['sharpness'].min():.1f}  "
                 f"中位数={ok['sharpness'].median():.1f}  max={ok['sharpness'].max():.1f}  "
                 f"P5={ok['sharpness'].quantile(0.05):.1f}")
    lines.append(f"亮度均值             : min={ok['mean_lum'].min():.1f} 中位={ok['mean_lum'].median():.1f} max={ok['mean_lum'].max():.1f}")
    lines.append(f"背景占比             : min={ok['bg_ratio'].min():.3f} 中位={ok['bg_ratio'].median():.3f} max={ok['bg_ratio'].max():.3f}")
    lines.append("")
    lines.append("各类别 × （张数 / 背景占比中位 / 清晰度中位 / 前景框面积占比中位）")
    for cls in CLASS_NAMES_EN:
        g = ok[ok["cls"] == cls]
        if len(g) == 0:
            continue
        lines.append(f"  {CLASS_NAMES_ZH[cls]:<6s}({cls:<10s}) n={len(g):4d}  "
                     f"bg={g['bg_ratio'].median():.3f}  "
                     f"sharp={g['sharpness'].median():8.1f}  "
                     f"bbox={g['bbox_area_ratio'].median():.3f}  "
                     f"lum={g['mean_lum'].median():5.1f}")
    summary = "\n".join(lines)
    with open(os.path.join(REPORT_DIR, "audit_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)

    # ---------------- 图 1：类别分布 ----------------
    counts = [int((ok["cls"] == c).sum()) for c in CLASS_NAMES_EN]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars = ax.bar([CLASS_NAMES_ZH[c] for c in CLASS_NAMES_EN], counts,
                  color="#4C78A8", edgecolor="black", linewidth=0.6)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 8, str(c), ha="center", fontsize=10)
    ax.axhline(np.mean(counts), color="red", ls="--", lw=1.2,
               label=f"均值 {np.mean(counts):.0f} 张/类")
    ax.set_ylabel("图片数量")
    ax.set_title(f"原始数据集类别分布（共 {sum(counts)} 张，最大/最小 = {max(counts)/min(counts):.2f}）")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(os.path.join(REPORT_DIR, "fig_class_dist_raw.png"))
    plt.close(fig)

    # ---------------- 图 2：清晰度 / 背景占比 / 亮度 ----------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].hist(ok["sharpness"], bins=60, color="#72B7B2", edgecolor="black", lw=0.4)
    axes[0].axvline(ok["sharpness"].quantile(0.05), color="red", ls="--", lw=1.2, label="P5 分位")
    axes[0].set_title("清晰度分布（Laplacian 方差）")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Laplacian 方差")
    axes[0].legend()

    axes[1].hist(ok["bg_ratio"], bins=60, color="#F58518", edgecolor="black", lw=0.4)
    axes[1].set_title("背景像素占比分布")
    axes[1].set_xlabel("背景占比")

    axes[2].scatter(ok["bbox_area_ratio"], ok["bg_ratio"], s=5, alpha=0.45, c="#4C78A8")
    axes[2].set_title("前景框面积占比 vs 背景占比")
    axes[2].set_xlabel("前景外接框面积占比")
    axes[2].set_ylabel("背景像素占比")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "fig_size_blur_bg.png"))
    plt.close(fig)

    # ---------------- 图 3：背景估计与前景框示意 ----------------
    rng = np.random.RandomState(0)
    samples = ok.sample(6, random_state=1)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, (_, r) in zip(axes.flat, samples.iterrows()):
        im = Image.open(os.path.join(RAW_DIR, r["cls"], r["fname"])).convert("RGB")
        arr = np.asarray(im)
        ax.imshow(arr)
        x0, y0, x1, y1 = r["x0"], r["y0"], r["x1"], r["y1"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   edgecolor="red", lw=1.8))
        ax.set_title(f"{CLASS_NAMES_ZH[r['cls']]}·{r['fname']}\n"
                     f"背景占比={r['bg_ratio']:.2f} 框占比={r['bbox_area_ratio']:.2f}",
                     fontsize=8)
        ax.axis("off")
    fig.suptitle("背景色估计与前景外接框检测结果（红框为自动检测到的物体范围）", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "fig_border_background.png"))
    plt.close(fig)

    # ---------------- 图 4：各类别样例拼图 ----------------
    fig, axes = plt.subplots(len(CLASS_NAMES_EN), 5, figsize=(9, 2.0 * len(CLASS_NAMES_EN)))
    for r_i, cls in enumerate(CLASS_NAMES_EN):
        g = ok[ok["cls"] == cls]
        for c_i in range(5):
            ax = axes[r_i, c_i]
            ax.axis("off")
            if c_i < len(g):
                row = g.iloc[rng.randint(len(g))]
                ax.imshow(Image.open(os.path.join(RAW_DIR, row["cls"], row["fname"])).convert("RGB"))
            if c_i == 0:
                ax.set_ylabel(CLASS_NAMES_ZH[cls])
                ax.text(-0.08, 0.5, CLASS_NAMES_ZH[cls], transform=ax.transAxes,
                        rotation=90, va="center", ha="right", fontsize=11)
    fig.suptitle("TrashNet 各类别随机样例（处理前）", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "fig_grid_raw.png"))
    plt.close(fig)

    print(f"\n[输出] {os.path.join(REPORT_DIR, 'audit.csv')}")
    print(f"[输出] {os.path.join(REPORT_DIR, 'audit_summary.txt')}")
    print(f"[输出] 4 张统计图已保存到 {REPORT_DIR}")


if __name__ == "__main__":
    main()
