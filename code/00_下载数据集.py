# -*- coding: utf-8 -*-
"""
00_下载数据集.py
====================================================================
功能：
    从 HuggingFace 镜像站（hf-mirror.com）下载 TrashNet 公开数据集
    的 512x384 缩放版本（dataset-resized.zip，约 43 MB），并解压到
    「dataset/raw_trashnet」目录。

为什么要下这个文件：
    TrashNet 是 Thung & Yang (2016) 发布的垃圾分类图像数据集，原始图片
    由作者在白色背景上棚拍获得，共 6 个类别、2527 张图片。
      - 我们只下载其「缩放版」，因为原始版（3.6 GB）分辨率过高，
        而本次实验的输入分辨率不超过 224x224，原始版属于冗余下载。
      - 下载后我们**不会直接使用**该数据集：后续 01、02 脚本会做
        完整性检查、近重复去除、前景裁剪、重新划分等二次处理，
        详见「数据说明文档.txt」。

参数说明：
    MIRROR      : 镜像站根地址（国内直连 huggingface.co 会超时）
    REPO        : 数据集仓库名
    FILENAME    : 仓库中的文件名
    OUT_ROOT    : 数据集总目录

运行方式：
    python 00_下载数据集.py
====================================================================
"""

import os
import sys
import zipfile
import shutil
import urllib.request

# ------------------------- 可配置参数 -------------------------
MIRROR = "https://hf-mirror.com"                       # 镜像站根地址
REPO = "datasets/garythung/trashnet"                   # 数据集仓库
FILENAME = "dataset-resized.zip"                       # 要下载的文件（512x384）
EXPECT_SIZE = 42_800_000                               # 期望大小（字节，约 42.8 MB，仅用于校验）

# 以本脚本所在目录为基准，定位到上一级的「数据集」工作目录
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(CODE_DIR)                # 上一级 = 大作业根目录
OUT_ROOT = os.path.join(PROJECT_DIR, "dataset")
RAW_DIR = os.path.join(OUT_ROOT, "raw_trashnet")
ZIP_PATH = os.path.join(OUT_ROOT, FILENAME)

# 请求头：镜像站的 CDN 会拦截没有 User-Agent 的请求
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) trashnet-course-hw/1.0"}


def download(url: str, dst: str, min_bytes: int = 1_000_000) -> None:
    """带进度条地把 url 下载到 dst；若本地已存在且大小合理则跳过。

    Parameters
    ----------
    url       : 下载地址
    dst       : 本地保存路径
    min_bytes : 判定“已下载完成”的最小字节数，防止半截文件被误认为完整
    """
    if os.path.exists(dst) and os.path.getsize(dst) >= min_bytes:
        print(f"[跳过] 已存在：{dst}  ({os.path.getsize(dst)/1e6:.1f} MB)")
        return

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        print(f"[开始] {url}\n       预期大小 {total/1e6:.1f} MB")
        got = 0
        with open(dst, "wb") as f:
            while True:
                chunk = resp.read(1024 * 256)      # 每次读 256 KB
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if total:
                    pct = got * 100 / total
                    bar = "#" * int(pct // 3)
                    sys.stdout.write(f"\r       {pct:5.1f}% |{bar:<33}| {got/1e6:6.1f} MB")
                    sys.stdout.flush()
    print("\n[完成] 下载结束")


def main() -> None:
    url = f"{MIRROR}/{REPO}/resolve/main/{FILENAME}"
    download(url, ZIP_PATH)

    # ---------- 校验 zip 是否完整 ----------
    if not zipfile.is_zipfile(ZIP_PATH):
        sys.exit(f"[错误] 文件不是有效的 zip：{ZIP_PATH}，请删除后重试")
    if os.path.getsize(ZIP_PATH) < EXPECT_SIZE * 0.9:
        sys.exit(f"[错误] 文件偏小（{os.path.getsize(ZIP_PATH)/1e6:.1f} MB），可能下载不完整")

    # ---------- 解压（解压后结构为 raw_trashnet/dataset-resized/<类别名>/*.jpg） ----------
    if os.path.isdir(RAW_DIR) and any(os.scandir(RAW_DIR)):
        print(f"[跳过] 已解压：{RAW_DIR}")
    else:
        os.makedirs(RAW_DIR, exist_ok=True)
        print(f"[解压] -> {RAW_DIR}")
        with zipfile.ZipFile(ZIP_PATH) as zf:
            zf.extractall(RAW_DIR)

    # ---------- 打印原始数据集概览，确认拿到的是预期数据 ----------
    print("\n===== 原始数据概览 =====")
    total = 0
    for split in sorted(os.listdir(RAW_DIR)):
        split_dir = os.path.join(RAW_DIR, split)
        if not os.path.isdir(split_dir):
            continue
        print(f"[{split}]")
        for cls in sorted(os.listdir(split_dir)):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            n = len([f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            total += n
            print(f"    {cls:<12s} {n:5d} 张")
    print(f"合计：{total} 张")


if __name__ == "__main__":
    main()
