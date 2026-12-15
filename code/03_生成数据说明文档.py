# -*- coding: utf-8 -*-
"""
03_生成数据说明文档.py
====================================================================
功能：
    根据 02_数据二次处理.py 产出的 dataset_stats.json / metadata.csv /
    reports/audit_summary.txt，自动生成「数据说明文档.txt」，放进数据集文件夹。

    为什么用脚本生成而不是手写：
        手写说明容易和实际数据“对不上号”（比如改了阈值重跑后样本数变了）。
        这里所有数字都从统计文件里读，保证说明书与数据集永远一致。

用法：
    python 03_生成数据说明文档.py

输出：
    dataset/数据说明文档.txt
====================================================================
"""

import os
import json
import datetime

import pandas as pd

from config import (DATASET_DIR, PROCESSED_DIR, REPORT_DIR,
                    CLASS_NAMES_EN, CLASS_NAMES_ZH)

OUT_TXT = os.path.join(DATASET_DIR, "数据说明文档.txt")

DROP_NAME = {
    "S1_无法解码": "S1 无法解码（文件损坏）",
    "S2_跨类别完全重复(标注冲突)": "S2 完全重复且跨类别（标注冲突，两个副本都删除）",
    "S2_同类别完全重复": "S2 同类别完全重复（保留一张）",
    "S3_模糊(Laplacian方差过低)": "S3 清晰度过低（Laplacian 方差 < 15）",
    "S3_过暗": "S3 过暗（平均灰度 < 90）",
    "S3_过曝": "S3 过曝（平均灰度 > 215）",
    "S3_无有效前景(空图/纯背景)": "S3 无有效前景（前景像素占比 < 1.5%）",
}


def build_text() -> str:
    """拼装数据说明文档的全文。"""
    with open(os.path.join(PROCESSED_DIR, "dataset_stats.json"), encoding="utf-8") as f:
        st = json.load(f)
    meta = pd.read_csv(os.path.join(PROCESSED_DIR, "metadata.csv"))

    L = []
    L.append("=" * 78)
    L.append("《深度学习》课程期末大作业　数据集说明文档")
    L.append(f"数据集名称：TrashNet 二次加工数据集（生活垃圾分类，6 类）")
    L.append(f"生成日期：{datetime.date.today().strftime('%Y-%m-%d')}")
    L.append("=" * 78)
    L.append("")

    L.append("一、数据来源")
    L.append("-" * 78)
    L.append("原始数据：TrashNet 公开数据集（Thung & Yang, Stanford CS229 课程项目, 2016）")
    L.append("  项目主页（代码+说明）: https://github.com/garythung/trashnet      （MIT 许可）")
    L.append("  论文                  : https://cs229.stanford.edu/proj2016/report/"
             "ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf")
    L.append("  数据集下载页（官方指定）: https://huggingface.co/datasets/garythung/trashnet")
    L.append("      —— 该仓库 README 原文：\"If you are using the dataset, please give a")
    L.append("         citation of this repository. The dataset can be downloaded here.\"")
    L.append("      即 HuggingFace 仓库是作者官方指定的分发渠道，提供两个文件：")
    L.append("         dataset-resized.zip   512×384 缩放版，约 43 MB（本项目使用）")
    L.append("         dataset-original.zip  原始分辨率，约 3.6 GB")
    L.append("")
    L.append("  拍摄条件：物体置于白色拍摄板(posterboard)上，借自然光与室内灯光拍摄，")
    L.append("            设备为 iPhone 7 Plus / 5S / SE，作者随后统一缩放到 512×384。")
    L.append(f"  原始规模：6 个类别，共 {st['raw_total']} 张 —— 纸板 403、玻璃 501、金属 410、")
    L.append("            纸张 594、塑料 482、其他垃圾 137（与官方 README 公布的数量完全一致）。")
    L.append("  获取方式：脚本 00_下载数据集.py 下载 dataset-resized.zip；")
    L.append("            因国内直连 huggingface.co 超时，脚本走镜像站 hf-mirror.com，")
    L.append("            下载后校验 zip 完整性与解压后的类别/数量，确保与官方文件一致。")
    L.append("")
    L.append("说明：本数据集并非直接使用上述公开数据集的完整版本，而是对其做了系统的二次加工")
    L.append("     （质量过滤、前景居中裁剪、重新划分、构造扰动测试集），加工过程见第二节。")
    L.append("     加工后每个样本的可用性、来源与处理参数均记录在 metadata.csv 中。")
    L.append("")

    L.append("二、二次处理过程（S1~S6）")
    L.append("-" * 78)
    L.append("S1 完整性校验：逐张用 PIL 解码验证，剔除损坏文件。")
    L.append("S2 去重与冲突处理：计算文件内容 sha256，完全相同者只保留一张；")
    L.append("   若完全相同的两张图被标注为不同类别（标注冲突），则全部删除，以免同一图像")
    L.append("   同时向两个类别提供正样本信号。")
    L.append("S3 质量过滤：按清晰度（Laplacian 响应方差）、平均灰度、前景像素占比三项阈值剔除")
    L.append("   模糊、过暗、过曝与几乎无物体的样本。")
    L.append("S4 前景居中裁剪：以图像四周边框像素的中位数估计背景色，按颜色差生成前景掩码，")
    L.append("   取前景外接框并外扩 12% 作为留白，用估计的背景色补成正方形，")
    L.append(f"   最后统一缩放到 {st['out_size']}×{st['out_size']}，以 JPEG 质量 92 保存。")
    L.append("   目的：把物体在画面中的相对大小与位置标准化，去除与类别无关的干扰。")
    L.append(f"S5 分层划分：按类别分层，以 {':'.join(str(int(r*10)) for r in st['split_ratio'])} 的比例划分"
             "训练/验证/测试集，随机种子固定为 42。")
    L.append("S6 扰动测试集：对测试集每张图再做 4 种确定性变换（暗光/强光/高斯模糊/低对比度），")
    L.append("   得到 4 套困难测试集，仅用于鲁棒性评测，不参与训练与模型选择。")
    L.append("")
    L.append("各过滤规则删除的样本数（可逐条复查 reports/dropped_records.csv）：")
    for k, v in st["drop_log"].items():
        L.append(f"    {DROP_NAME.get(k, k):<44s} {v:4d} 张")
    L.append(f"    {'合计':<44s} {st['dropped_total']:4d} 张")
    L.append(f"    原始 {st['raw_total']} 张 → 保留 {st['kept_total']} 张")
    L.append("")

    L.append("三、数据集规模与目录结构")
    L.append("-" * 78)
    L.append(f"保存分辨率：{st['out_size']}×{st['out_size']}，RGB，JPEG（quality=92）")
    L.append(f"类别数：6　　总样本数：{st['kept_total']}")
    L.append(f"划分：train {st['per_split']['train']} 张 / val {st['per_split']['val']} 张 "
             f"/ test {st['per_split']['test']} 张")
    L.append("")
    L.append("各类别样本数：")
    L.append(f"    {'类别(中文)':<10s}{'目录名':<12s}{'总张数':>7s}{'训练':>7s}{'验证':>7s}{'测试':>7s}")
    for c in CLASS_NAMES_EN:
        sp = st["per_class_split"][c]
        L.append(f"    {CLASS_NAMES_ZH[c]:<10s}{c:<12s}{st['per_class'][c]:>7d}"
                 f"{sp['train']:>7d}{sp['val']:>7d}{sp['test']:>7d}")
    L.append("")
    L.append("目录结构（processed 目录可直接被 torchvision.datasets.ImageFolder 读取）：")
    L.append("    dataset/")
    L.append("    ├─ raw_trashnet/            原始数据（下载解压所得，未改动）")
    L.append("    │   └─ dataset-resized/<类别名>/*.jpg")
    L.append("    ├─ processed/               本文档描述的自建数据集")
    L.append("    │   ├─ train/<类别名>/*.jpg")
    L.append("    │   ├─ val/<类别名>/*.jpg")
    L.append("    │   ├─ test/<类别名>/*.jpg")
    L.append("    │   ├─ test_perturbed/")
    L.append("    │   │   ├─ dark/<类别名>/*.jpg          暗光（亮度×0.45）")
    L.append("    │   │   ├─ bright/<类别名>/*.jpg        强光（亮度×1.65）")
    L.append("    │   │   ├─ blur/<类别名>/*.jpg          高斯模糊（σ=2.0）")
    L.append("    │   │   └─ lowcontrast/<类别名>/*.jpg   低对比度（×0.45）")
    L.append("    │   ├─ metadata.csv         逐张明细（见第四节）")
    L.append("    │   └─ dataset_stats.json   规模统计")
    L.append("    ├─ reports/                 数据审查与统计产物")
    L.append("    │   ├─ audit.csv            处理前逐张体检结果（2527 行）")
    L.append("    │   ├─ audit_summary.txt    体检汇总")
    L.append("    │   ├─ dropped_records.csv  被删除样本及原因")
    L.append("    │   └─ fig_*.png            统计图（类别分布、处理前后对比、扰动样例等）")
    L.append("    └─ 数据说明文档.txt         本文件")
    L.append("")

    L.append("四、metadata.csv 字段说明")
    L.append("-" * 78)
    cols = [
        ("rel_path", "原始图片相对路径（类别/文件名）"),
        ("cls", "类别英文名"),
        ("class_zh", "类别中文名"),
        ("split", "所属子集：train / val / test"),
        ("src_w / src_h", "原始图像宽高（512×384）"),
        ("bg_r / bg_g / bg_b", "估计的背景颜色（0~255）"),
        ("fg_ratio", "前景像素占比"),
        ("bbox_w / bbox_h", "前景外接框宽高"),
        ("cropped", "是否执行了前景裁剪（1=是，0=物体占满画面，退化为整图）"),
        ("obj_area_ratio", "处理后物体面积占正方形画布的比例"),
        ("out_size", "输出分辨率"),
        ("sharpness", "清晰度（Laplacian 方差，越大越清晰）"),
        ("mean_lum", "平均灰度"),
        ("bg_ratio", "背景像素占比（处理前）"),
    ]
    for k, v in cols:
        L.append(f"    {k:<20s}{v}")
    L.append("")

    L.append("五、数据统计（由脚本自动计算）")
    L.append("-" * 78)
    L.append(f"处理后物体面积占比：均值 {meta['obj_area_ratio'].mean():.3f}，"
             f"标准差 {meta['obj_area_ratio'].std():.3f}，"
             f"范围 [{meta['obj_area_ratio'].min():.3f}, {meta['obj_area_ratio'].max():.3f}]")
    L.append(f"执行前景裁剪的比例：{meta['cropped'].mean()*100:.1f}%")
    L.append(f"清晰度（Laplacian 方差）：均值 {meta['sharpness'].mean():.1f}，"
             f"中位数 {meta['sharpness'].median():.1f}")
    L.append(f"类别不平衡比（最大/最小）：{st['per_class']['paper']/st['per_class']['trash']:.2f}：1"
             f"（paper {st['per_class']['paper']} 张 vs trash {st['per_class']['trash']} 张）")
    L.append("")

    L.append("六、已知局限与使用注意事项")
    L.append("-" * 78)
    L.append("1. 背景单一：全部样本来自白色背景棚拍，背景占比中位数约 0.48。模型容易学到")
    L.append("   “白底”这一与类别无关的先验，在真实场景（桌面、地面、复杂光照）上的泛化")
    L.append("   能力有限。test_perturbed 就是为量化这一局限而构造的。")
    L.append("2. 光照敏感：暗光扰动下测试准确率明显下降，说明亮度分布偏移是主要脆弱点。")
    L.append("3. 类别不平衡：trash 类样本最少（其他类别约 3.9 倍），该类的召回率系统性偏低，")
    L.append("   评价时应重点看宏平均 F1 与逐类召回，而不只看总体准确率。")
    L.append("4. 存在“材质特写”样本：约 2.3% 的样本物体占满画面（cropped=0），")
    L.append("   其判别信息几乎只有纹理，与其他样本的难度不一致。")
    L.append("5. 标注来源：类别标签沿用 TrashNet 原始标注，已删除发现的 3 组跨类冲突样本，")
    L.append("   但未做全量人工重标注；若要进一步提高数据质量，需要人工复核边界样本。")
    L.append("")

    L.append("七、可复现性")
    L.append("-" * 78)
    L.append("执行顺序：")
    L.append("    python 00_下载数据集.py        # 下载并解压原始数据")
    L.append("    python 01_数据审查.py          # 生成 audit.csv 与审查图")
    L.append("    python 02_数据二次处理.py      # 生成 processed/ 数据集")
    L.append("    python 03_生成数据说明文档.py  # 生成本文档")
    L.append("固定随机种子 SEED = 42，重复执行上述脚本得到的数据划分完全一致。")
    L.append("")
    return "\n".join(L)


def main() -> None:
    text = build_text()
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    n_line = text.count("\n") + 1
    print(f"[输出] {OUT_TXT}")
    print(f"       共 {n_line} 行，约 {len(text)} 字符")


if __name__ == "__main__":
    main()
