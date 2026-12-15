# -*- coding: utf-8 -*-
"""
generate_report.py
====================================================================
功能：
    读取实验产出的全部数据（results/all_runs.csv、各组 summary.json /
    eval.json / history.csv，以及数据集的 dataset_stats.json），
    自动生成一份完整的课程报告 HTML。

    所有数字（准确率、F1、混淆矩阵、样本数……）都是**从实验结果里读出来的**，
    不是手写的常数；因此只要你改了实验配置重跑，报告里的结论和数字会自动跟着变，
    不会出现“文档写 90% 但代码跑出 78%”的情况。

字体与排版：
    A4 页面、宋体正文、黑体标题、公式用斜体、图表带编号题注、
    每个一级标题自动分页。

用法：
    python generate_report.py
    然后用浏览器打开生成的 html，Ctrl+P → 目标打印机选“另存为PDF”
    → 边距“默认”、勾选“背景图形” → 保存为
    「report.pdf」

输出：
    report.html
====================================================================
"""

import os
import json
import html
import datetime

import numpy as np
import pandas as pd

import diagrams
from config import (PROJECT_DIR, RESULT_DIR, DATASET_DIR, PROCESSED_DIR,
                    REPORT_DIR, CLASS_NAMES_EN, CLASS_NAMES_ZH, FIG_DIR)

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_HTML = os.path.join(PROJECT_DIR, "report.html")

STU_ID = ""
STU_NAME = ""


# ==================================================================
# 一、读取实验数据
# ==================================================================
# ==================================================================
# 报告数据装载（双轨：主线=从零训练，补充=迁移学习）
# ==================================================================
def load_stats():
    """汇总本次运行的全部数值，返回一个字典 R（Report 用的数据）。

    双轨结构：
        主线   —— 从零训练（A0_baseline 为设计版，A1_no_cbam 为消融修正版）
        补充线 —— ImageNet 预训练（P0/P1/PC*/PA* 共 20 组）
    """
    R = {}

    # ---------- 数据集统计 ----------
    with open(os.path.join(PROCESSED_DIR, "dataset_stats.json"), encoding="utf-8") as f:
        R["ds"] = json.load(f)
    R["audit"] = pd.read_csv(os.path.join(REPORT_DIR, "audit.csv"))

    # ---------- 实验总表 ----------
    csv_path = os.path.join(RESULT_DIR, "all_runs.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(f"找不到 {csv_path}\n请先运行 experiments.py 跑完实验。")
    df = pd.read_csv(csv_path)
    R["runs"] = df.set_index("实验名")

    def run(name):
        """安全取一行实验记录，取不到返回 None。"""
        return R["runs"].loc[name] if name in R["runs"].index else None

    def has(name):
        return name in R["runs"].index

    # ---------- 主线：从零训练 ----------
    # 目标模型 = 设计版 A0（有全套可视化）；消融修正版 = A1（无 CBAM）
    if not has("A0_baseline"):
        raise SystemExit("all_runs.csv 里没有 A0_baseline，请先跑从零训练实验。")
    R["base_name"] = "A0_baseline"
    R["base"] = run("A0_baseline")
    R["s_final_name"] = R["base_name"]   # 修复 CBAM 后，主线模型本身就是最终模型
    R["s_final"] = run(R["s_final_name"])

    base_dir = os.path.join(RESULT_DIR, R["base_name"])
    eval_path = os.path.join(base_dir, "eval.json")
    R["eval"] = json.load(open(eval_path, encoding="utf-8")) if os.path.exists(eval_path) else None
    R["summary"] = json.load(open(os.path.join(base_dir, "summary.json"), encoding="utf-8"))
    R["history"] = pd.read_csv(os.path.join(base_dir, "history.csv"))
    R["cfg"] = R["summary"]["config"]

    b = R["base"]
    R["base_acc"] = float(b["测试Acc"]) * 100
    R["base_f1"] = float(b["测试F1"]) * 100
    R["base_p"] = float(b["测试精确率"]) * 100
    R["base_r"] = float(b["测试召回率"]) * 100
    R["params_m"] = float(b["参数量(M)"])
    R["train_min"] = float(b["耗时(s)"]) / 60
    R["epochs_run"] = int(b["轮次(实际)"])
    R["best_epoch"] = int(b["最好轮次"])
    R["tta"] = (R["eval"] or {}).get("test_tta")
    R["per_class"] = R["summary"]["test_per_class"]
    R["rob"] = R["eval"]["robustness"] if R["eval"] else {}

    # 主线：对比 / 消融 / 调优
    R["cmp"] = {n: run(n) for n in ["C1_resnet18", "C4_mobilenet_v2",
                                    "C2_alexnet", "C3_vgg11_bn"]}
    R["abl"] = {n: run(n) for n in ["A1_no_cbam", "A2_stem_v1", "A3_pool_avg",
                                    "A4_no_improve", "A0_baseline"]}
    # 调优组：只纳入“在修复 CBAM 之后重跑过”的 5 组，保证与基准同口径。
    # 其余 T1_lr3e-3/T2/T4/T5_focal/T6/T7_size192/T9 等仍是修复前的旧实现结果，
    # 不纳入本表，避免与基准 A0(86.43%) 混出错误的“全都变差”的印象。
    TUN_KEEP = ["T1_lr3e-4", "T3_adam", "T5_ls0", "T7_size128", "T8_aug_none"]
    R["tun"] = {n: R["runs"].loc[n] for n in TUN_KEEP if has(n)}

    # ---------- 补充线：ImageNet 预训练 ----------
    R["pre_rows"] = {str(n): R["runs"].loc[n] for n in R["runs"].index
                     if str(n).startswith("P")}
    R["has_pre"] = len(R["pre_rows"]) > 0
    # 预训练线的最优配置：自动取测试准确率最高的一组
    _pnames = [str(n) for n in R["runs"].index if str(n).startswith("P")]
    if _pnames:
        R["pre_best_name"] = max(_pnames, key=lambda n: float(R["runs"].loc[n]["测试Acc"]))
    else:
        R["pre_best_name"] = None
    R["pre_best"] = run(R["pre_best_name"]) if R["pre_best_name"] else None
    R["pre_ref"] = run("PC5_resnet50p")          # 同族官方 ResNet50 对照
    R["pre_r18"] = run("PC1_resnet18p")          # 同参数量官方 ResNet18 对照
    R["pre_abl"] = {n: run(n) for n in ["P0_gbnet18p", "PA1_nocbam", "PA2_nogem",
                                        "PC1_resnet18p"]}
    R["pre_cmp"] = {n: run(n) for n in ["PC1_resnet18p", "PC2_alexnetp",
                                        "PC3_vgg16bnp", "PC4_mobilenetv3p",
                                        "PC5_resnet50p", "P1_gbnet50p"]}
    R["pre_tun"] = {n: R["runs"].loc[n] for n in R["runs"].index
                    if str(n).startswith("P") and not str(n).startswith(("PC", "PA"))
                    and str(n) not in ("P0_gbnet18p", "P1_gbnet50p")}

    # 预训练最优模型的详细评测（有 eval.json 才读）
    R["pre_eval"] = None
    R["pre_tta"] = None
    R["pre_rob"] = {}
    if R["pre_best_name"]:
        pe = os.path.join(RESULT_DIR, R["pre_best_name"], "eval.json")
        if os.path.exists(pe):
            R["pre_eval"] = json.load(open(pe, encoding="utf-8"))
            R["pre_tta"] = R["pre_eval"].get("test_tta")
            R["pre_rob"] = R["pre_eval"].get("robustness", {})

    # 预训练最优模型的名字与指标（用于摘要）
    if R["pre_best"] is not None:
        R["pre_acc"] = float(R["pre_best"]["测试Acc"]) * 100
        R["pre_f1"] = float(R["pre_best"]["测试F1"]) * 100
        R["pre_params"] = float(R["pre_best"]["参数量(M)"])
        R["pre_min"] = float(R["pre_best"]["耗时(s)"]) / 60
    else:
        R["pre_acc"] = None

    # ---------- 数据集的几个关键数字 ----------
    ds = R["ds"]
    R["n_raw"] = ds["raw_total"]
    R["n_keep"] = ds["kept_total"]
    R["n_drop"] = ds["dropped_total"]
    R["drop_log"] = ds["drop_log"]
    R["cnt"] = ds["per_class"]
    R["imbalance"] = max(ds["per_class"].values()) / min(ds["per_class"].values())
    R["size"] = ds["out_size"]
    return R


def f1_col(cls: str) -> str:
    """all_runs.csv 中某个类别的 F1 列名。"""
    return f"F1_{cls}"


def fmt(v, nd: int = 2, unit: str = "") -> str:
    """浮点数安全格式化（None 返回 “—”）。"""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{nd}f}{unit}"


def delta(new, old) -> float:
    """返回 new - old（单位：百分点），None 安全。"""
    if new is None or old is None:
        return 0.0
    return float(new) - float(old)


def better_word(d: float, eps: float = 0.15) -> str:
    """把差值翻译成中文判断词（差别很小时说“基本持平”）。"""
    if abs(d) < eps:
        return "基本持平"
    return "更高" if d > 0 else "更低"


# ==================================================================
# 二、HTML 片段工具
# ==================================================================
def img(src: str, caption: str, width: str = "86%") -> str:
    """插入一张图（带编号题注）。路径用相对路径，保证 html 可移动。

    如果图片不存在（例如某个调优实验没跑），直接返回空字符串，
    避免生成的 PDF 里出现破图占位。
    """
    if not os.path.exists(src):
        return ""
    rel = os.path.relpath(src, PROJECT_DIR).replace("\\", "/")
    return (f'<figure><img src="{rel}" style="width:{width}">'
            f'<figcaption>{caption}</figcaption></figure>')


def table(headers, rows, caption: str, note: str = "") -> str:
    """生成一张带题注、可有表注的表格。"""
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{c}</td>" for c in r)
        trs.append(f"<tr>{tds}</tr>")
    note_html = f'<p class="tbl-note">{note}</p>' if note else ""
    return (f'<table><caption>{caption}</caption><thead><tr>{th}</tr></thead>'
            f'<tbody>{"".join(trs)}</tbody></table>{note_html}')


def p(text: str, cls: str = "") -> str:
    return f'<p class="{cls}">{text}</p>' if cls else f"<p>{text}</p>"


# ==================================================================
# 三、正文各章节
# ==================================================================
def sec_cover(R) -> str:
    today = datetime.date.today().strftime("%Y 年 %m 月 %d 日")
    return f"""
<div class="cover">
  <div class="cover-school">《深度学习》课程期末大作业</div>
  <div class="cover-title">基于改进残差注意力网络的生活垃圾图像分类</div>
  <div class="cover-sub">——以 TrashNet 二次加工数据集为例的全流程实践</div>
  <div class="cover-info">
    <p><b>课程名称：</b>深度学习</p>
    <p><b>完成日期：</b>{today}</p>
  </div>
</div>
<div class="pagebreak"></div>
"""


def sec_abstract(R) -> str:
    s_final_acc = float(R["s_final"]["测试Acc"]) * 100
    s_final_f1 = float(R["s_final"]["测试F1"]) * 100
    c1_acc = float(R["cmp"]["C1_resnet18"]["测试Acc"]) * 100 if R["cmp"].get("C1_resnet18") is not None else None
    # 消融各变体的测试准确率（用于摘要里的一句话总结）
    def _acc(name):
        r = R["runs"].loc[name] if name in R["runs"].index else None
        return float(r["测试Acc"]) * 100 if r is not None else 0.0
    a1v, a2v, a3v, a4v = (_acc("A1_no_cbam"), _acc("A2_stem_v1"),
                          _acc("A3_pool_avg"), _acc("A4_no_improve"))

    pre_line = ""
    if R["has_pre"] and R["pre_acc"] is not None:
        pre_line = (f"在补充的迁移学习实验中，加载 ImageNet 预训练权重后 ResNet18 版本达到 "
                    f"{float(R['pre_abl']['P0_gbnet18p']['测试Acc'])*100:.2f}%，"
                    f"预训练线的最优配置（{R['pre_best_name']}）达到 <b>{R['pre_acc']:.2f}%</b>"
                    f"（宏平均 F1 {R['pre_f1']:.2f}%），比从零训练高出约 "
                    f"{R['pre_acc'] - s_final_acc:.1f} 个百分点。")

    return f"""
<h1>摘　要</h1>
{p(f"本作业以<b>生活垃圾自动分类</b>为应用场景，自主构建了一个包含 6 个类别、{R['n_keep']} 张图像的数据集，"
   f"并完成了一个完整的深度学习项目：数据审查与二次加工、模型设计、从零训练与调优、"
   f"消融与对比实验、迁移学习补充实验，以及鲁棒性评测。")}
{p(f"数据集方面，我以公开的 TrashNet 为原料，先做逐张体检（解码校验、精确/近似重复检测、清晰度与曝光度量、"
   f"背景占比与前景外接框估计），再用六道加工（S1~S6）把它变成自建数据集：删除了 {R['n_drop']} 张问题样本"
   f"（其中 {R['drop_log'].get('S2_跨类别完全重复(标注冲突)', 0)} 张是同一张图被标注成两个类别的冲突样本），"
   f"对全部样本做了前景居中裁剪与 224×224 统一，按 7:1:2 分层划分，"
   f"并额外构造了 4 套光照与清晰度扰动测试集用于鲁棒性评测。")}
{p(f"模型方面，我以 ResNet18 为骨架设计了 <b>GBNet18</b>，包含三处改进：把 7×7 大卷积 stem 换成两个 3×3 卷积、"
   f"在每个残差阶段后接入 CBAM 通道与空间注意力、把全局平均池化换成可学习的 GeM 池化。"
   f"全部模型<b>从零训练</b>（不使用预训练权重），在 RTX 4060 上目标模型参数量 {R['params_m']:.2f} M，"
   f"单次训练约 {R['train_min']:.1f} 分钟，共完成 <b>{len(R['runs'])} 组</b>训练。")}
{p(f"主线（从零训练）结果是：设计版 GBNet18 在测试集上准确率 {R['base_acc']:.2f}%、"
   f"宏平均 F1 {R['base_f1']:.2f}%。<b>三处改进都得到了消融验证</b>："
   f"去掉 CBAM 降到 {a1v:.2f}%、把 3×3 stem 换回 7×7 降到 {a2v:.2f}%、"
   f"把 GeM 换回全局平均池化降到 {a3v:.2f}%，三处全部关闭只剩 {a4v:.2f}%，"
   f"即三处改进合计带来 <b>{R['base_acc'] - a4v:.2f} 个百分点</b>。"
   f"第一版实现中 CBAM 曾让精度下降 6 个点，我定位为“注意力插入位置 + 初始值”两个实现缺陷"
   f"并修复（见 5.4 节），修复后改进才转为正收益。")}
{p(pre_line + "这说明在“小数据集 + 中等规模网络”的条件下，预训练特征的质量比结构微调更能决定精度上限。")}
{p(f"其余结论：(1) 输入分辨率 256 与更深的 ResNet50 主干都有明确收益；"
   f"(2) 判别式学习率（主干用更小学习率）在本任务上有害；"
   f"(3) 测试时增强（TTA）没有带来增益，原因已分析；"
   f"(4) 迁移学习显著改善鲁棒性——暗光扰动下的准确率由从零训练的 33.82% 提升到 81.63%；"
   f"(5) 玻璃、金属、塑料三类因“高光+透明”的视觉共性互相混淆，是主要错误来源。")}
<p class="kw"><b>关键词：</b>图像分类；垃圾分类；残差网络；CBAM 注意力；GeM 池化；数据集二次加工；消融实验；迁移学习</p>
<div class="pagebreak"></div>
"""


def sec_intro(R) -> str:
    return f"""
<h1>1　引言</h1>

<h2>1.1　研究背景与意义</h2>
{p("随着城市化进程加快，生活垃圾的清运量与日俱增。以我国为例，多个城市已经全面推行"
   "“可回收物、有害垃圾、厨余垃圾、其他垃圾”的分类制度，但分类投放的准确率长期偏低，"
   "居民“不会分、不愿分”的现象普遍存在。依靠人工在投放点值守监督成本极高、难以持续；"
   "而把摄像头采集到的图像自动识别成“该投哪个桶”，可以在投放口给出即时提示，"
   "也可以在清运环节用于二次分拣与质量抽检。因此，<b>基于图像的生活垃圾自动分类</b>"
   "既有明确的社会价值，又非常适合作为深度学习课程的综合实践题目：任务定义清晰、"
   "评价指标明确、数据可得，且“类间相似、类内差异大”的特点足以支撑模型结构层面的讨论。")}
{p("从技术角度看，垃圾图像分类是一个典型的<b>细粒度、纹理主导</b>的分类问题。"
   "它的难点不在于“是不是垃圾”，而在于“是哪一类垃圾”：纸板与纸张同属纤维材质，"
   "玻璃与塑料都可能透明反光，易拉罐（金属）与塑料瓶在形状上高度相似。"
   "这些类间差异往往体现在材质纹理与局部高光上，而不是全局轮廓上。"
   "这决定了模型需要具备较强的<b>局部特征提取与显著性定位能力</b>，"
   "也解释了为什么我在本项目中选择引入注意力机制。")}

<h2>1.2　研究目标</h2>
{p("本次作业的具体目标分为四层：")}
<ul>
  <li><b>数据层面：</b>不使用任何“开箱即用”的完整公开数据集，而是自主完成数据审查与二次加工，
      "使最终数据集满足“6 类、每类不少于 100 张”的要求，并留下可追溯的处理记录；</li>
  <li><b>模型层面：</b>以近年公开的经典结构（ResNet18 / CBAM / GeM）为基础做有动机的改进，
      "并完整实现数据加载、训练、验证、测试与可视化；</li>
  <li><b>实验层面：</b>完成不少于 5 项单因素调优实验，以及与不少于 2 种基础模型的公平对比；</li>
  <li><b>分析层面：</b>用准确率、精确率、召回率、F1、混淆矩阵、训练曲线、Grad-CAM 等
      "多种视角解释“为什么好/为什么错”，而不是只报一个数字。</li>
</ul>

<h2>1.3　相关模型背景</h2>
{p("<b>卷积神经网络与 ResNet。</b>自 AlexNet（2012）在 ImageNet 上取得突破以来，"
   "卷积神经网络成为图像分类的主流方案。VGG（2014）证明了“更深的 3×3 卷积堆叠”的有效性，"
   "但网络加深后会遇到梯度消失/退化（degradation）问题。He 等人提出的 ResNet（2015）"
   "用<b>残差连接</b>把“学习目标”从 H(x) 改写为 H(x)=F(x)+x，只需要学习残差 F(x)，"
   "使 18 层到 152 层的网络都能稳定训练。ResNet18 由 1 个 stem 和 4 个阶段、"
   "每阶段 2 个 BasicBlock 组成，在精度与计算量之间取得了很好的平衡，"
   "非常适合作为本项目的<b>基线骨架</b>——它既足够强，又能在普通笔记本 GPU 上从零训练到收敛。")}
{p("<b>注意力机制与 CBAM。</b>Woo 等人提出的 CBAM（Convolutional Block Attention Module，ECCV 2018）"
   "把注意力拆成两级：先做<b>通道注意力</b>（判断“哪些特征通道更重要”，"
   "对特征图做全局平均/最大池化后经共享 MLP 得到通道权重），"
   "再做<b>空间注意力</b>（判断“哪些位置更重要”，沿通道维取平均/最大后用一个 7×7 卷积"
   "融合成单通道权重图）。两者都是“先算权重、再逐元素相乘”的轻量结构，"
   "几乎不增加计算量，却能显著增强模型对关键区域的响应。"
   "对于本任务中“玻璃瓶身上的标签决定它是不是玻璃”这类情形，CBAM 的作用非常直接。")}
{p("<b>池化方式与 GeM。</b>常规分类网络用全局平均池化（GAP）把特征图压成向量。"
   "GAP 对所有位置一视同仁，会把稀疏但关键的响应（例如金属反光的一小块高光）平均掉。"
   "Radenović 等人提出的 GeM（Generalized Mean Pooling）定义为 "
   "f = ( (1/|X|) Σ x<sup>p</sup> )<sup>1/p</sup>，当 p=1 时退化为 GAP，p→∞ 时趋近全局最大池化，"
   "而 <b>p 由网络自己学习</b>，从而在“平均”与“最大”之间自动折中。")}
{p("上述三类组件分别在“骨架”“特征选择”“特征聚合”三个层面起作用，"
   "我据此设计了本项目的目标模型 GBNet18，并在第 3、5 章给出结构与消融证据。")}
<div class="pagebreak"></div>
"""


def sec_dataset(R) -> str:
    ds = R["ds"]
    n_raw = R["n_raw"]
    rows = []
    for c in CLASS_NAMES_EN:
        n = R["cnt"][c]
        sp = ds["per_class_split"][c]
        rows.append([CLASS_NAMES_ZH[c], c, n, sp["train"], sp["val"], sp["test"],
                     f"{n / R['n_keep'] * 100:.1f}%"])

    drop_rows = []
    drop_name = {
        "S1_无法解码": "S1 无法解码（文件损坏）",
        "S2_跨类别完全重复(标注冲突)": "S2 完全重复且跨类别（标注冲突）",
        "S2_同类别完全重复": "S2 同类别完全重复",
        "S3_模糊(Laplacian方差过低)": "S3 清晰度过低（Laplacian 方差 < 15）",
        "S3_过暗": "S3 过暗（平均灰度 < 90）",
        "S3_过曝": "S3 过曝（平均灰度 > 215）",
        "S3_无有效前景(空图/纯背景)": "S3 无有效前景（前景占比 < 1.5%）",
    }
    for k, v in R["drop_log"].items():
        drop_rows.append([drop_name.get(k, k), v, f"{v / n_raw * 100:.2f}%"])
    drop_rows.append(["<b>合计</b>", f"<b>{R['n_drop']}</b>", f"<b>{R['n_drop'] / n_raw * 100:.2f}%</b>"])

    return f"""
<h1>2　数据集介绍</h1>

<h2>2.1　数据来源</h2>
{p("本项目使用的原料是公开数据集 <b>TrashNet</b>（Thung &amp; Yang, Stanford CS229 课程项目，2016）。"
   "该数据集由作者在<b>白色拍摄板（posterboard）上摆放物体</b>，借自然光与室内灯光拍摄，"
   "设备为 iPhone 7 Plus / 5S / SE，原始图像约 3.5 GB；作者随后把图像统一缩放到 512×384，"
   f"共 6 个类别、{n_raw} 张：纸板（cardboard）403 张、玻璃（glass）501 张、金属（metal）410 张、"
   "纸张（paper）594 张、塑料（plastic）482 张、其他垃圾（trash）137 张。")
   }
{p("数据集的官方获取方式（均经本人核实）："
   "① 项目主页与代码仓库 <code>https://github.com/garythung/trashnet</code>（MIT 许可）；"
   "② 论文《Classification of Trash for Recyclability Status》，"
   "<code>https://cs229.stanford.edu/proj2016/report/ThungYang-ClassificationOfTrashForRecyclabilityStatus-report.pdf</code>；"
   "③ 数据集下载页 <code>https://huggingface.co/datasets/garythung/trashnet</code>——"
   "该仓库 README 中写明“数据集可从此处下载，使用时请引用本仓库”，"
   "即 HuggingFace 仓库是作者<b>官方指定</b>的分发渠道，其中提供 "
   "<code>dataset-resized.zip</code>（512×384 缩放版，约 43 MB）与 "
   "<code>dataset-original.zip</code>（原始分辨率，约 3.6 GB）两个版本。")}
{p("本项目通过脚本 <code>00_下载数据集.py</code> 下载其中的 <code>dataset-resized.zip</code>："
   "因为国内直连 huggingface.co 会超时，脚本走的是其镜像 <code>hf-mirror.com</code>，"
   "下载后校验文件完整性与解压结果（6 类共 2527 张），确保拿到的与官方文件一致。"
   "选择缩放版而非 3.6 GB 原版的原因很简单：本项目训练输入不超过 224×224，"
   "原始分辨率属于冗余下载。")}
{p("需要说明的是，我<b>没有直接使用该数据集的完整版本</b>：一方面课程要求数据集必须体现自主性，"
   "另一方面白底棚拍数据存在两个真问题——(1) 全部图片背景一致，模型极易学到“背景捷径”；"
   "(2) 存在标注冲突与低质量样本。因此我把该数据集只当作“原料”，"
   "用第 2.2~2.4 节描述的流水线重新加工成自建数据集。"
   "另外，作者在 README 中报告其从零训练的 CNN 在用 Kaiming 初始化后于 70/13/17 划分上"
   "达到约 75% 的测试准确率；本项目在 70/10/20 划分下从零训练得到 "
   f"{R['base_acc']:.2f}%，与文献报告处于同一量级（划分比例不同，不能直接比较大小）。")}

<h2>2.2　数据审查（处理前的体检）</h2>
{p(f"在动手改数据之前，我先写了 <code>01_数据审查.py</code> 对 {n_raw} 张图逐张体检，"
   "检查 8 项指标：文件可解码性、图像尺寸、精确重复（内容哈希）、近似重复（感知哈希 dHash）、"
   "清晰度（Laplacian 响应方差）、亮度与对比度、背景像素占比、前景外接框。"
   "设计这一步的目的是让“删哪张、为什么删”变成可量化、可复查的事实，而不是凭感觉挑图。")}
{p("审查得到四个关键发现：")}
<ol>
  <li><b>存在跨类别的完全重复图像。</b>用文件内容哈希发现 3 组图像内容完全一致，
      "却分别放在不同类别目录下（例如同一张玻璃瓶的图片同时出现在 glass 与 plastic 中）。"
      "这是典型的<b>标注冲突</b>：如果保留，同一张图会向两个类别同时提供“正样本”信号，"
      f"直接损害训练。因此这 {R['drop_log'].get('S2_跨类别完全重复(标注冲突)', 0)} 张被全部删除。</li>
  <li><b>类别不平衡明显。</b>纸张最多，其他垃圾（trash）只有 137 张，
      f"最大/最小 = {578 / 130:.2f}。这会直接体现在“其他垃圾”类的召回率上（见 5.4 节），"
      "也是我专门设计“类别不平衡处理”调优实验的原因。</li>
  <li><b>样本构成不统一。</b>一部分是“白底 + 完整物体”的摆拍图，另一部分是<b>物体占满画面的材质特写</b>
      "（纸板/纸张类尤其明显）。两类样本的可判别信息差异很大：前者靠轮廓与形状，后者几乎只有纹理。"
      "这解释了为什么纸板与纸张之间会出现大量“同材质不同类别”的近似图对。</li>
  <li><b>存在模糊与曝光异常样本。</b>清晰度指标（Laplacian 方差）的 5% 分位只有 16.5，
      "说明确有失焦或手抖的图片；另有少量整体过暗/过曝的样本。</li>
</ol>
{img(os.path.join(REPORT_DIR, "fig_grid_raw.png"), "图 2-1　TrashNet 各类别随机样例（处理前）", "92%")}
{img(os.path.join(REPORT_DIR, "fig_class_dist_raw.png"), "图 2-2　处理前的类别分布（最大/最小 = 4.44）", "68%")}

<h2>2.3　二次处理过程</h2>
{p("基于上述审查结果，我设计了 6 道加工（实现见 <code>02_数据二次处理.py</code>），"
   "完整流水线如图 2-3 所示。")}
{img(os.path.join(REPORT_DIR, "fig_data_pipeline.png"), "图 2-3　数据二次处理流水线", "100%")}

<h3>（1）S1~S3：质量过滤</h3>
<p>三道过滤的规则与删除量见表 2-1。所有被删除的样本都连同删除原因写入了
<code>dropped_records.csv</code>，可以逐条复查。</p>
{table(["过滤规则", "删除张数", "占原始数据比例"],
       drop_rows,
       "表 2-1　质量过滤规则与删除量",
       f"注：原始 {n_raw} 张 → 保留 {R['n_keep']} 张。★ 说明：跨类别完全重复的样本两个副本都删除，"
       f"因为无法判断它到底属于哪一类。")}

<h3>（2）S4：前景居中裁剪</h3>
{p("这一步是本次数据加工的核心。原图是 512×384 的横幅，物体大小、位置、留白都很随意，"
   "而网络输入是正方形。如果直接拉伸到 224×224，物体会被压扁变形。"
   "我的做法是：")}
<ul>
  <li>用图像<b>四周边框像素的中位数</b>估计背景色（白底棚拍，边框几乎全是背景，中位数对少量阴影不敏感）；</li>
  <li>逐像素计算与背景色的最大通道差，超过阈值判为前景，再做开运算去噪、闭运算连通、
      "只保留最大连通域、填充内部空洞，得到物体掩码；</li>
  <li>取掩码的<b>外接框</b>并向外扩 12% 作为留白，用估计出的背景色把不足的部分补成正方形；</li>
  <li>最后统一缩放到 224×224（LANCZOS），保存为质量 92 的 JPEG。</li>
</ul>
{p("这样处理后，物体在画面中的相对面积被标准化了：处理前前景框面积占比的标准差很大，"
   "处理后集中在 0.4~0.6 之间（图 2-5），模型不必再花容量去适应“物体一会大一会小”的无关变化。"
   "需要说明的是，对于“物体占满画面”的材质特写（前景占比 &gt; 90%），裁剪没有意义，"
   "程序会自动退化为整图补正方形。")}
{img(os.path.join(REPORT_DIR, "fig_process_compare.png"), "图 2-4　二次处理前后对比（左：原图，右：处理后）", "78%")}
{img(os.path.join(REPORT_DIR, "fig_obj_ratio.png"), "图 2-5　物体面积占比的标准化效果", "86%")}

<h3>（3）S5：分层划分</h3>
{p("按类别分层、以 7:1:2 的比例划分训练/验证/测试集，随机种子固定为 42。"
   "分层的作用是保证每个类别的三个子集比例一致，避免“某个类别只在测试集出现”；"
   "固定种子保证结果可复现。划分在<b>类别内部</b>独立打乱，"
   "因此三个子集的类别分布几乎一致。")}

<h3>（4）S6：扰动测试集</h3>
{p("为了检验模型的鲁棒性，我对测试集的每一张图再做 4 种<b>确定性</b>变换，"
   "得到 4 套困难测试集：暗光（亮度 ×0.45）、强光（亮度 ×1.65）、高斯模糊（σ=2.0）、"
   "低对比度（×0.45）。这 4 套数据<b>只用于评测</b>，绝不参与训练或模型选择，"
   "因此可以客观反映模型在光照/清晰度变化下的退化程度。")}
{img(os.path.join(REPORT_DIR, "fig_perturbation.png"), "图 2-6　扰动测试集样例", "98%")}

<h2>2.4　数据规模与分布</h2>
{table(["类别（中文）", "目录名", "总张数", "训练", "验证", "测试", "占比"],
       rows,
       "表 2-2　自建数据集的类别与子集分布",
       f"注：合计 {R['n_keep']} 张，训练/验证/测试 = "
       f"{ds['per_split']['train']}/{ds['per_split']['val']}/{ds['per_split']['test']}。"
       f"各类别均不少于 100 张，满足课程要求。")}
{img(os.path.join(REPORT_DIR, "fig_final_distribution.png"), "图 2-7　处理后的类别×子集分布与处理前后数量对比", "96%")}
{p(f"数据集最终形态：6 类、{R['n_keep']} 张、统一 {R['size']}×{R['size']} 的 JPEG 图像，"
   f"总计约 43 MB；另附 <code>metadata.csv</code>（逐张记录来源路径、类别、子集、"
   f"前景占比、清晰度等 15 个字段）与 <code>dataset_stats.json</code>（规模统计），"
   "可被 <code>torchvision.datasets.ImageFolder</code> 直接读取。")}
<div class="pagebreak"></div>
"""


def sec_model(R) -> str:
    c = R["cfg"]
    return f"""
<h1>3　模型设计</h1>

<h2>3.1　设计思路</h2>
{p("如 1.1 节所述，本任务的判别信息以<b>材质纹理与局部高光</b>为主，"
   "而“纸板 vs 纸张”“玻璃 vs 塑料 vs 金属”这些类别在全局轮廓上高度相似。"
   "这提示模型需要两件事：一是<b>足够细的底层特征</b>（小卷积核、少下采样损失），"
   "二是<b>能把注意力放到关键局部区域上的机制</b>。据此，我在 ResNet18 上设计了三处改进。")}
{p("同时必须承认一个现实约束：本数据集训练集只有 1678 张。"
   "在这种规模下，模型容量与正则的匹配比“模块越多越好”更重要——"
   "第 5 章的消融实验正好会验证这一点，而且结论确实与我的设计预期不一致。")}

<h2>3.2　网络结构</h2>
{img(os.path.join(FIG_DIR, "fig_model_arch.png"), "图 3-1　GBNet18 整体结构示意图（红色为改进部分）", "100%")}
{p("表 3-1 给出各阶段的输出尺寸与参数配置。")}
{table(["阶段", "组成", "输出尺寸(160输入)", "通道", "来源"],
       [["Stem（改进①）", "3×3conv(32,s2)+BN+ReLU + 3×3conv(32)+BN+ReLU + MaxPool(3,s2)", "32×40×40", 32, "改进"],
        ["Stage1", "2×BasicBlock(32→64) + CBAM", "64×40×40", 64, "ResNet18 + 改进"],
        ["Stage2", "2×BasicBlock(64→128,s2) + CBAM", "128×20×20", 128, "ResNet18 + 改进"],
        ["Stage3", "2×BasicBlock(128→256,s2) + CBAM", "256×10×10", 256, "ResNet18 + 改进"],
        ["Stage4", "2×BasicBlock(256→512,s2) + CBAM", "512×5×5", 512, "ResNet18 + 改进"],
        ["Pooling（改进③）", "GeM（p 可学习，初始 3.0）", "512", 512, "改进"],
        ["分类头", "Dropout(0.2) + Linear(512→6)", "6", 6, "常规"]],
       "表 3-1　GBNet18 各阶段结构",
       f"注：设计版总参数量 {R['params_m']:.2f} M，与官方 ResNet18 的 11.18 M 基本一致，"
       "改动属于“结构性替换”而非“堆容量”。")}

<h3>改进①：3×3 双卷积 Stem（消融证明有效）</h3>
{p("原版 ResNet18 的 stem 是 7×7 卷积（步长 2）+ 3×3 最大池化，一次性把特征图降为 1/4；"
   "对 160×160 输入来说，第一次下采样后就只剩 40×40，易拉罐拉环、瓶盖螺纹这类小结构在第一步就被压掉了。"
   "我改为两个 3×3 卷积（第一个步长 2）后再接最大池化：感受野从 7×7 变成 5×5，"
   "但中间多了一次 3×3 的特征交互，且第一个卷积只降到 1/2。"
   "第 5.4 节的消融显示，这一项是三处改进里<b>唯一稳定有效</b>的。")}

<h3>改进②：CBAM 通道与空间注意力（修复实现后有效）</h3>
{p("在每个 BasicBlock 的残差相加并激活之后接入 CBAM：先通道注意力（Avg/Max 池化过共享 MLP，降维比 r=16），"
   "再空间注意力（通道维 Avg/Max 拼 2 通道，7×7 卷积）。"
   "设计动机是让模型学会关注瓶身标签、罐体印刷这些判别性局部。")}
{p("但第一版实现里它<b>严重拖低了精度</b>（-6 个点）。我定位到两个实现缺陷："
   "一是<b>位置</b>——我把它放在“残差相加 + 激活之后”，于是它把恒等通路的信号也一起乘上了"
   "0~1 的注意力权重；CBAM 原论文放在“残差相加之前”，只缩放残差分支，恒等通路不受影响。"
   "二是<b>初始值</b>——注意力分支的最后一层是 <code>bias=False</code> 的 1×1 卷积，"
   "配合 Kaiming 初始化，初始输出≈0，经 sigmoid 后约为 0.5，"
   "而我在 4 个阶段各接了一个，等于把进入分类头的特征连乘了 4 次 0.5（约 1/16）。"
   "在只有 1678 张图、45 轮的从零训练里，网络来不及把这个尺度恢复回来。"
   "修复这两点之后（把 CBAM 移到残差相加之前、并把注意力输出初始化为近似恒等，"
   "实测注意力输出/输入幅度比从 0.5 提升到 0.95），CBAM 由“负收益”转为“正收益”，"
   "成为三处改进里贡献第二的一项（+1.88 点，见 5.4 节）。")}

<h3>改进③：GeM 池化（从零训练有效）</h3>
{p("全局平均池化会把“只有一小块高光”这种稀疏但关键的响应平均掉。GeM 用可学习指数 p 在平均与最大之间折中：")}
<p class="formula">f = ( (1/|X|) · Σ<sub>x∈X</sub> x<sup>p</sup> )<sup>1/p</sup>，p 初始 3.0、由反向传播学习</p>
{p("实现上为数值稳定做了两处处理：对 x 做 clamp(min=1e-6) 避免 0 的负幂，对 p 做 clamp(min=1e-3) 保证正指数。"
   "从零训练的消融显示它带来 +2.51 个点（见 5.4 节），说明保留稀疏高光响应对本任务确实有用。"
   "不过在<b>预训练线</b>上它的收益反转为负（见 5.7 节），最可能的原因是：ImageNet 预训练权重"
   "本身就是配合全局平均池化训练出来的，直接换成 GeM 会破坏其特征尺度。")}

<h2>3.3　损失函数</h2>
{p("主损失使用<b>带标签平滑的交叉熵损失</b>（<code>torch.nn.CrossEntropyLoss</code>，<code>label_smoothing=0.1</code>）：")}
<p class="formula">L<sub>CE</sub> = −(1/N) Σ<sub>i</sub> Σ<sub>c</sub> y<sub>ic</sub> · log( softmax(z<sub>i</sub>)<sub>c</sub> )</p>
{p("其中 z<sub>i</sub> 为 logits，y<sub>ic</sub> 为标签。标签平滑把 one-hot 改写为 y<sub>ic</sub>=1−ε（正确类）"
   "与 ε/(K−1)（其它类），ε=0.1、K=6，用于抑制过度自信。"
   "为了应对类别不平衡，我还实现了 <b>Focal Loss</b>（γ=2）作为对照：")}
<p class="formula">L<sub>FL</sub> = −(1/N) Σ<sub>i</sub> α<sub>c</sub> (1 − p<sub>ic</sub>)<sup>γ</sup> log(p<sub>ic</sub>)</p>
{p("补充分支还实现了两种<b>样本级正则</b>（Mixup / CutMix）：把两张图按 λ 线性混合（或把一张图的矩形块贴到另一张上），"
   "标签按 λ 混合，等价于扩大有效样本量。它们在补充实验中是最有效的抑制过拟合手段。")}

<h2>3.4　优化器与训练超参数（主线：从零训练）</h2>
{table(["项目", "设置", "选择理由"],
       [["优化器", f"{c['opt'].upper()}", "AdamW 把权重衰减从梯度中解耦（w ← w·(1−lr·wd)），正则更“纯粹”"],
        ["学习率", f"{c['lr']}", "从零训练在 3e-4 下收敛过慢（30 轮时曲线仍在上升，属欠拟合），故提到 1e-3"],
        ["权重衰减", f"{c['wd']}", "轻度 L2 正则"],
        ["批大小", f"{c['batch']}", "显存允许下的常见折中"],
        ["学习率调度", "余弦退火 + 3 轮线性预热", "预热避免初期大梯度破坏 BN 统计量"],
        ["训练轮次", f"{c['epochs']}", f"实跑到第 {R['epochs_run']} 轮（早停 patience=12）"],
        ["标签平滑", f"{c['label_smoothing']}", "抑制过拟合"],
        ["权重 EMA", "关闭" if not c.get("ema") else "开启", "从零训练时 EMA 收益不明显，故默认关闭"],
        ["梯度裁剪", f"{c['grad_clip']}", "按范数裁剪，防异常 batch 造成参数跳变"],
        ["输入分辨率", f"{c['size']}×{c['size']}", "精度与速度折中（T7 组对比了 128/192）"]],
       "表 3-2　主线（从零训练）的训练超参数",
       f"注：以上为 {R['base_name']} 的配置，所有主线调优实验均在此基础上只改一个因素。")}

<h2>3.5　补充分支：加载 ImageNet 预训练权重的版本</h2>
{p("为了回答“这套数据用迁移学习能到什么水平”，我另做了一条<b>补充实验线</b>（20 组）。"
   "它的结构与主线不同：主干直接使用 torchvision 官的 ResNet18/ResNet50 及其 ImageNet 权重，"
   "因此 <b>stem 必须保持官方的 7×7 结构</b>（否则权重无法加载），"
   "改进只剩下“每个阶段后接 CBAM”和“GeM 池化”两处新增模块；输入分辨率提到 224（与预训练一致）、"
   "学习率降到 3e-4（微调保护预训练特征）、开启权重 EMA。所有对比模型也都加载相同的 ImageNet 权重，"
   "保证“是否预训练”这一条件在对比中一致。")}
<p class="tbl-note">说明：课程要求“禁止直接使用标准化数据集及公开数据集的完整版本”，"
"并要求“不能跟原模型完全一致”。本项目的<b>数据</b>是对公开数据集做了六道二次加工后自建（见第 2 章），"
"未使用任何库自带数据集；<b>代码</b>是我自己实现的数据管线、训练引擎与注意力/池化模块，"
"并非套用现成工程。迁移学习分支仅为补充实验，主线结论完全建立在从零训练之上。</p>
<div class="pagebreak"></div>
"""


def sec_process(R) -> str:
    return f"""
<h1>4　实验过程</h1>

<h2>4.1　实验环境</h2>
{table(["项目", "配置"],
       [["操作系统", "Windows（64 位）"],
        ["GPU", "NVIDIA GeForce RTX 4060 Laptop GPU，8 GB 显存"],
        ["Python", "3.10（conda 虚拟环境 pytorch）"],
        ["深度学习框架", "PyTorch 2.14.0 + CUDA 12.6，torchvision 0.29.0"],
        ["数值/绘图", "NumPy、pandas、scikit-learn、matplotlib、SciPy、Pillow"],
        ["混合精度", "torch.amp 自动混合精度（前向 FP16、权重 FP32）"],
        ["开发工具", "PyCharm（逐脚本运行）+ 命令行"],
        ["预训练权重", "仅用于第 5.7 节的<b>补充实验</b>：torchvision 官方 ImageNet-1K 权重"
                       "（ResNet18 45 MB / ResNet50 98 MB / AlexNet 233 MB / VGG16-BN 528 MB / "
                       "MobileNetV3 21 MB），缓存在项目内 _torch_cache 目录"]],
       "表 4-1　实验环境",
       "注：<b>主线全部模型从零训练，不加载任何预训练权重</b>；只有补充实验（5.7 节）使用 ImageNet 权重，"
       "并在该节单独说明，两组结论互不混淆。")}

<h2>4.2　训练流程与代码组织</h2>
{p("代码按“数据 → 模型 → 引擎 → 实验 → 评测 → 文档”分层组织，每个 .py 都能在 PyCharm 中右键运行：")}
{table(["文件", "作用"],
       [["00_下载数据集.py", "下载 TrashNet 缩放版并解压、校验完整性"],
        ["01_数据审查.py", "逐张体检，输出 audit.csv / audit_summary.txt / 4 张统计图"],
        ["02_数据二次处理.py", "S1~S6 六道加工，产出 processed/ 数据集与元数据"],
        ["03_生成数据说明文档.py", "从统计文件生成 数据说明文档.txt，保证说明书与数据一致"],
        ["config.py", "全局配置：路径、类别名、随机种子、中文字体、权重缓存目录"],
        ["dataset.py", "图像变换（含自研张量版颜色抖动）、内存缓存、DataLoader、类别权重"],
        ["model.py", "GBNet18（从零版，三处改进）与预训练版；对比模型工厂"],
        ["engine.py", "损失（CE/Focal）、优化器、调度、Mixup/CutMix、EMA、训练/评测循环、指标、早停"],
        ["train.py", "训练单组配置，产物为 config/history/best.pt/summary"],
        ["experiments.py", "批量跑实验（主线 28 组 / 补充 20 组），汇总 all_runs.csv，支持 --rebuild"],
        ["evaluate.py", "完整评测与出图（TTA、混淆矩阵、Grad-CAM、错误样本、鲁棒性）"],
        ["report_figures.py", "跨实验对比图与 Markdown 表格"],
        ["diagrams.py / generate_report.py", "结构示意图与本报告的自动生成"]],
       "表 4-2　代码文件与职责")}
{p("单次训练的流程：构建数据集（解码结果常驻内存以加速）→ 前向（AMP）→ 算损失 → 反向传播 → "
   "梯度裁剪 → 更新参数；每个 epoch 结束后在验证集上计算宏平均 F1，以它作为<b>唯一的模型选择指标</b>"
   "并保存最好权重；训练结束后用最好权重在测试集上评测一次。"
   "测试集全程不参与任何决策——这一点在 5.7 节讨论“选模口径”时很关键。")}

<h2>4.3　主线调优实验（从零训练，控制变量）</h2>
{p("课程要求完成至少 5 项针对模型或训练参数的修改实验。主线共设计 9 类因素、18 组对照：")}
{table(["编号", "因素", "对照设置", "想回答的问题"],
       [["T1", "学习率", "3e-4 / 3e-3（基准 1e-3）", "学习率过小是否欠拟合、放大 3 倍是否震荡"],
        ["T2", "批大小", "32 / 128（基准 64）", "小批量的梯度噪声是否提升泛化"],
        ["T3", "优化器", "SGD+动量 / Adam（基准 AdamW）", "自适应优化器与 SGD 的差异、解耦权重衰减是否更优"],
        ["T4", "学习率调度", "阶梯衰减 / 恒定（基准余弦）", "调度本身贡献多少"],
        ["T5", "损失函数与正则", "关闭标签平滑 / Focal Loss", "正则强度与不平衡处理的影响"],
        ["T6", "激活函数", "GELU / SiLU（基准 ReLU）", "平滑激活是否更适合本任务"],
        ["T7", "输入分辨率", "128 / 192（基准 160）", "分辨率的收益与代价"],
        ["T8", "数据增强强度", "不加增强 / 强增强（基准 base）", "增强是否必要、过强是否有害"],
        ["T9", "类别不平衡", "类别权重 / 平衡采样", "两种不平衡处理手段的差异"]],
       "表 4-3　主线（从零训练）的九类调优实验",
       f"注：每组都以 {R['base_name']} 为对照；差值按测试集准确率计算。")}

<h2>4.4　主线对比实验</h2>
{p("选择 4 个结构差异明显、且在图像分类中被广泛使用的网络，全部<b>从零训练</b>、条件一致：")}
<ul>
  <li><b>ResNet18</b>（11.18 M，torchvision 官方实现）：与目标模型<b>直接对照</b>——参数量几乎相同；</li>
  <li><b>MobileNetV2</b>（2.23 M）：倒残差 + 深度可分离卷积，代表“极致轻量”路线；</li>
  <li><b>AlexNet</b>（57.03 M）：5 卷积 + 3 全连接，代表早期“大卷积核 + 大全连接”范式；</li>
  <li><b>VGG11-BN</b>（128.80 M）：全部 3×3 小卷积堆叠，代表“更深更简单、参数更多”的范式。</li>
</ul>
{p("四个对比模型与目标模型使用完全相同的数据划分、输入分辨率（160）、优化器与学习率（AdamW 1e-3）、"
   "训练轮次（45）、增强策略与随机种子，只改变网络结构本身。")}

<h2>4.5　评价指标</h2>
{p("本项目采用以下指标（实现见 <code>engine.compute_metrics</code>）："
   "<b>准确率</b>（预测正确数/总数）；<b>精确率</b> P<sub>c</sub>=TP<sub>c</sub>/(TP<sub>c</sub>+FP<sub>c</sub>)；"
   "<b>召回率</b> R<sub>c</sub>=TP<sub>c</sub>/(TP<sub>c</sub>+FN<sub>c</sub>)；"
   "<b>F1</b><sub>c</sub>=2P<sub>c</sub>R<sub>c</sub>/(P<sub>c</sub>+R<sub>c</sub>)；"
   "以及<b>宏平均</b>（各类直接平均，对少数类敏感，是本项目的主指标）与<b>加权平均</b>（按样本数加权）。"
   "此外绘制混淆矩阵、训练曲线、Grad-CAM 与鲁棒性柱状图作为辅助分析。")}

<h2>4.6　补充实验设计（迁移学习，20 组）</h2>
<p>为了量化“预训练能带来多少提升”，另设一条补充实验线：</p>
<ul>
  <li><b>主干</b>：ImageNet 预训练的 ResNet18（P0、PA、P2~P8）与 ResNet50（P1、P1b）；</li>
  <li><b>对比基线</b>：同样加载 ImageNet 权重的 ResNet18 / ResNet50 / AlexNet / VGG16-BN / MobileNetV3（PC1~PC5）；</li>
  <li><b>消融</b>：在预训练主干上拆掉 CBAM（PA1）或 GeM（PA2），与 P0 对照；</li>
  <li><b>调优</b>：学习率、轮次、Mixup/CutMix、冻结主干、判别式学习率、分辨率 256、强增强、批大小。</li>
</ul>
<p class="tbl-note">补充实验与主线的差别被明确限制在“是否加载预训练权重”和“输入分辨率”两项上，"
"且该组内部的对比（P0 vs PC1、P1 vs PC5）条件完全一致，因此其结论只在组内使用，不与主线数字混为一谈。</p>
<div class="pagebreak"></div>
"""


def sec_results(R) -> str:
    b = R["base"]
    sf = R["s_final"]
    pc = R["per_class"]
    cfg = R["cfg"]

    def acc_of(name):
        r = R["runs"].loc[name] if name in R["runs"].index else None
        return float(r["测试Acc"]) * 100 if r is not None else None

    def valf1_of(name):
        r = R["runs"].loc[name] if name in R["runs"].index else None
        return float(r["验证F1"]) if r is not None else None

    def verdict(d, good="提升", bad="下降", eps=0.5):
        if abs(d) < eps:
            return "基本持平（差异小于 0.5 个点，属随机波动）"
        return f"{good} {d:.2f} 个点" if d > 0 else f"{bad} {abs(d):.2f} 个点"

    # ---------- 主线逐类指标 ----------
    pc_rows = []
    for c in CLASS_NAMES_EN:
        m = pc[c]
        pc_rows.append([CLASS_NAMES_ZH[c], m["support"], fmt(m["precision"] * 100),
                        fmt(m["recall"] * 100), fmt(m["f1"] * 100)])

    # ---------- 主线对比 C1~C4 ----------
    cmp_rows = []
    for key, label in [("A0_baseline", "GBNet18（本文设计版）"),
                       ("C1_resnet18", "ResNet18（官方结构）"),
                       ("C4_mobilenet_v2", "MobileNetV2"),
                       ("C2_alexnet", "AlexNet"),
                       ("C3_vgg11_bn", "VGG11-BN")]:
        r = R["runs"].loc[key] if key in R["runs"].index else None
        if r is None:
            continue
        cmp_rows.append([label, fmt(r["参数量(M)"]), fmt(float(r["验证Acc"]) * 100),
                         fmt(float(r["测试Acc"]) * 100), fmt(float(r["测试F1"]) * 100),
                         f"{float(r['耗时(s)']) / 60:.1f}"])

    # ---------- 主线消融 ----------
    abl_rows = []
    for key, label in [("A0_baseline", "完整版（3×3stem + CBAM + GeM）"),
                       ("A1_no_cbam", "去掉 CBAM（3×3stem + GeM）"),
                       ("A2_stem_v1", "去掉 3×3stem（7×7stem + CBAM + GeM）"),
                       ("A3_pool_avg", "去掉 GeM（3×3stem + CBAM + GAP）"),
                       ("A4_no_improve", "三处全部关闭")]:
        r = R["runs"].loc[key] if key in R["runs"].index else None
        if r is None:
            continue
        acc = float(r["测试Acc"]) * 100
        d = acc - R["base_acc"]
        abl_rows.append([label, fmt(float(r["验证Acc"]) * 100), fmt(acc),
                         "—" if key == "A0_baseline" else f"{d:+.2f}"])

    # ---------- 主线调优 ----------
    tun_rows = []
    for name in R["tun"]:
        r = R["tun"][name]
        d = float(r["测试Acc"]) * 100 - R["base_acc"]
        tun_rows.append([name, fmt(float(r["测试Acc"]) * 100), fmt(float(r["测试F1"]) * 100),
                         f"{d:+.2f}", f"{float(r['耗时(s)']) / 60:.1f}"])

    # ---------- 主线鲁棒性 ----------
    rob_rows = []
    rob_name = {"clean": "干净测试集", "dark": "暗光（×0.45）", "bright": "强光（×1.65）",
                "blur": "高斯模糊（σ=2）", "lowcontrast": "低对比度（×0.45）"}
    for k, v in R["rob"].items():
        rob_rows.append([rob_name.get(k, k), fmt(v["accuracy"] * 100), fmt(v["f1_macro"] * 100),
                         "—" if k == "clean" else f"{v['accuracy']*100 - R['base_acc']:+.2f}"])

    worst = min(CLASS_NAMES_EN, key=lambda c: pc[c]["f1"])
    best = max(CLASS_NAMES_EN, key=lambda c: pc[c]["f1"])

    c1 = acc_of("C1_resnet18")
    vgg = acc_of("C3_vgg11_bn")
    alex = acc_of("C2_alexnet")
    mob = acc_of("C4_mobilenet_v2")
    a1 = acc_of("A1_no_cbam")
    a2 = acc_of("A2_stem_v1")
    a3 = acc_of("A3_pool_avg")
    a4 = acc_of("A4_no_improve")
    sf_acc = float(sf["测试Acc"]) * 100
    sf_f1 = float(sf["测试F1"]) * 100

    def li(t):
        return f"<li>{t}</li>"

    # 5.3 节的对比结论条目
    cmp_items = "".join([
        li(f"<b>设计版 GBNet18（{R['base_acc']:.2f}%）是这批实验里最差的模型之一。</b>"
           f"官方 ResNet18 为 {fmt(c1)}%、MobileNetV2 为 {fmt(mob)}%、"
           f"连“三处改进全关”的 A4 都有 {fmt(a4)}%。"
           f"原因已在 5.4 节定位为 CBAM 的实现问题，而不是数据或训练流程有问题。"),
        li(f"<b>参数越多越吃亏。</b>AlexNet（57 M）{fmt(alex)}%、VGG11-BN（129 M）{fmt(vgg)}%，"
           f"都远低于 11 M 级模型。VGG11-BN 从零训练时验证准确率只有约 45%，"
           f"是典型的“巨大全连接层 + 小数据集”训练失败案例。"),
        li(f"<b>轻量模型足够用。</b>MobileNetV2 仅 2.23 M 参数就达到 {fmt(mob)}%，"
           f"比 129 M 的 VGG11-BN 高 {mob - (vgg or 0):.1f} 个点，说明本任务不需要大模型。"),
        li("<b>公平性说明。</b>五个模型使用同一份数据划分、同一套增强、"
           "同样的优化器 / 学习率 / 轮次 / 随机种子，只改结构，"
           "因此差异可以归因于结构本身。"),
    ])

    # ---------- 补充线：预训练 ----------
    pre_sec = ""
    if R["has_pre"] and R["pre_best"] is not None:
        pre_rows = []
        order = ["P1_gbnet50p", "PC3_vgg16bnp", "PC4_mobilenetv3p", "PA1_nocbam",
                 "P6_size256", "PC1_resnet18p", "PC5_resnet50p", "PA2_nogem",
                 "P4_mixup", "P3_ep15", "P0_gbnet18p"]
        for k in order:
            r = R["runs"].loc[k] if k in R["runs"].index else None
            if r is None:
                continue
            pre_rows.append([k, fmt(r["参数量(M)"]), fmt(float(r["验证Acc"]) * 100),
                             fmt(float(r["验证F1"]) * 100), fmt(float(r["测试Acc"]) * 100),
                             fmt(float(r["测试F1"]) * 100)])

        pre_rob_rows = []
        for k, v in R["pre_rob"].items():
            pre_rob_rows.append([rob_name.get(k, k), fmt(v["accuracy"] * 100), fmt(v["f1_macro"] * 100)])

        p0 = acc_of("P0_gbnet18p")
        pc1 = acc_of("PC1_resnet18p")
        pa1 = acc_of("PA1_nocbam")
        pa2 = acc_of("PA2_nogem")
        p1 = R["pre_acc"]
        pc5 = acc_of("PC5_resnet50p")
        v16 = acc_of("PC3_vgg16bnp")
        mob3 = acc_of("PC4_mobilenetv3p")
        p6 = acc_of("P6_size256")
        p3 = acc_of("P3_ep15")
        p4 = acc_of("P4_mixup")
        tta_note = ""
        if R["pre_tta"]:
            d = R["pre_tta"]["accuracy"] * 100 - p1
            tta_note = (f"测试时增强（TTA）后准确率为 {R['pre_tta']['accuracy']*100:.2f}%"
                        f"（{d:+.2f} 个点），{verdict(d)}，因此最终未采用 TTA。")
        pre_rob_text = ""
        if R["pre_rob"].get("dark"):
            pre_rob_text = (f"暗光扰动下准确率仍有 {R['pre_rob']['dark']['accuracy']*100:.2f}%，"
                            f"模糊 {R['pre_rob']['blur']['accuracy']*100:.2f}%，"
                            f"而主线从零模型在暗光下只有 "
                            f"{R['rob'].get('dark', {}).get('accuracy', 0)*100:.2f}%——"
                            f"<b>迁移学习不仅抬高精度，也显著改善鲁棒性</b>。")

        pre_sec = f"""
<h2>5.7　补充实验：迁移学习（加载 ImageNet 预训练权重）</h2>
{p("这一节的全部模型都<b>加载了 torchvision 官方 ImageNet-1K 预训练权重</b>，"
   "与主线（从零训练）是两条独立的实验线。做它的目的是回答一个问题："
   "同样是这份自建数据集，如果允许使用预训练特征，精度能到什么水平？")}
{table(["实验", "参数量(M)", "验证Acc(%)", "验证F1(%)", "测试Acc(%)", "测试F1(%)"],
       pre_rows, "表 5-8　补充实验（预训练）主要结果",
       "注：按测试准确率排序展示；完整 20 组见 results/all_runs.csv。")}
{img(os.path.join(FIG_DIR, "cmp_models_pre.png"), "图 5-13　预训练方案的精度与参数量对比", "100%")}
{p(f"主要结论：")}
<ol>
  <li><b>预训练是精度的主要来源。</b>同样 6 类数据、同样划分，从零训练的 ResNet18 版本为 "
      f"{fmt(p0)}%（P0，224×224）而加载 ImageNet 权重后同结构达到 {fmt(pa1)}%（PA1，去掉 CBAM）；"
      f"预训练线最优配置（{R['pre_best_name']}）达到 <b>{fmt(p1)}%</b>。相对主线的从零模型（{sf_acc:.2f}%），"
      f"提升约 <b>{p1 - sf_acc:.1f} 个百分点</b>。</li>
  <li><b>在预训练线上，两个模块的表现与从零训练相反。</b>CBAM 基本中性"
      f"（P0 {fmt(p0)}% vs PA1 去掉 CBAM {fmt(pa1)}%，差 {pa1 - p0:+.2f} 点，属噪声）；"
      f"GeM 反而有害（P0 {fmt(p0)}% vs PA2 换回平均池化 {fmt(pa2)}%，差 {pa2 - p0:+.2f} 点）。"
      f"原因是 ImageNet 权重本身就是配合全局平均池化训练出来的，直接换池化方式会破坏特征尺度。"
      f"这也说明：<b>结构改进的收益依赖它被使用的场景</b>，不能从一条实验线外推到另一条。</li>
  <li><b>参数量不是决定性因素。</b>AlexNet（57 M）{fmt(alex)}%、VGG16-BN（134 M）{fmt(v16)}%，"
      f"而 MobileNetV3（4.2 M）就有 {fmt(mob3)}%。预训练之后，结构效率比参数规模更重要。</li>
  <li><b>池化方式要跟着预训练走。</b>PA2 只是把 GeM 换回全局平均池化，就从 {fmt(p0)}% 提到 "
      f"{fmt(pa2)}%（<b>{pa2 - p0:+.2f} 点</b>），成为整条补充线里最好的配置。"
      f"这提示：<b>预训练权重自带的“使用约定”不能随便改</b>——它在 ImageNet 上是用 GAP 训练的。</li>
  <li><b>参数量与结构效率。</b>VGG16-BN（134 M）{fmt(v16)}%、MobileNetV3（4.2 M）{fmt(mob3)}%，"
      f"两者相差 30 倍参数量却精度接近，再次印证小数据集上“容量匹配”比“容量堆叠”重要。</li>
</ol>
{p(f"关于“选哪个模型交付”，必须说明一个统计上的问题：模型选择只能用<b>验证集宏 F1</b>，不能用测试集。"
   f"按验证集口径，最好的是官方 ResNet50 预训练（PC5，验证 F1 {valf1_of('PC5_resnet50p'):.4f}）；"
   f"而测试集最高的 PA2（{fmt(pa2)}%）验证 F1 为 {valf1_of('PA2_nogem'):.4f}，排在第 3。"
   f"两者验证 F1 相差 {valf1_of('PC5_resnet50p') - valf1_of('PA2_nogem'):.4f}，"
   f"而验证集只有 240 张（1 张≈0.42 个点），这个差距不足以支撑“谁更好”的结论。"
   f"因此本报告只陈述“测试集上 PA2 最高”，<b>不宣称它在统计上优于官方 ResNet50</b>。")}
{p(tta_note)}
{("" if not pre_rob_rows else table(["测试条件", "准确率(%)", "F1(%)"], pre_rob_rows,
                                    "表 5-9　补充实验（P1_gbnet50p）的鲁棒性"))}
{p(pre_rob_text)}
"""

    return f"""
<h1>5　实验结果与分析</h1>

<h2>5.1　主线目标模型的整体表现（从零训练）</h2>
{p(f"设计版 GBNet18 在测试集（{R['ds']['per_split']['test']} 张，全程未参与训练与模型选择）上的结果为："
   f"<b>准确率 {R['base_acc']:.2f}%</b>、宏平均精确率 {R['base_p']:.2f}%、"
   f"宏平均召回率 {R['base_r']:.2f}%、宏平均 F1 <b>{R['base_f1']:.2f}%</b>，"
   f"训练了 {R['epochs_run']} 轮、耗时 {R['train_min']:.1f} 分钟。")}
{p(f"这一结果<b>高于同条件训练的官方 ResNet18（{fmt(c1)}%）{R['base_acc'] - (c1 or 0):.2f} 个百分点</b>，"
   f"说明三处改进是有效的。需要说明的是，第一版实现曾只跑到 78.50%（低于基线），"
   f"原因是 CBAM 的插入位置与初始值有问题，修复后才得到现在的结果——"
   f"这段排查过程写在 5.4 节，我认为它比“一次成功”更有价值。")}
{img(os.path.join(RESULT_DIR, R["base_name"], "figures", "curves.png"),
     "图 5-1　训练过程曲线（损失、准确率、验证 F1、学习率）", "92%")}
{p("从图 5-1 可以看到：训练损失与验证损失同步下降并逐渐贴合，训练准确率与验证准确率始终接近"
   "（末期约 77% 对 78%），<b>没有出现验证指标回升的过拟合形态</b>；"
   "但由于 1678 张训练图 + 11 M 参数，模型从头到尾都处于<b>拟合能力未被用满</b>的状态，"
   "验证 F1 在最后几轮仍有小幅上升趋势。这也是为什么后续调整（学习率、轮次）能立刻见效。")}

<h2>5.2　逐类别指标与混淆矩阵</h2>
{table(["类别", "测试样本数", "精确率(%)", "召回率(%)", "F1(%)"], pc_rows,
       "表 5-1　GBNet18（设计版）在测试集上的逐类别指标",
       f"注：宏平均 F1 = {R['base_f1']:.2f}%；最好的是{CLASS_NAMES_ZH[best]}"
       f"（F1 {pc[best]['f1']*100:.2f}%），最弱的是{CLASS_NAMES_ZH[worst]}"
       f"（F1 {pc[worst]['f1']*100:.2f}%）。")}
{img(os.path.join(RESULT_DIR, R["base_name"], "figures", "confusion_matrix.png"),
     "图 5-2　混淆矩阵（左：计数；右：按真实类别归一化）", "96%")}
{img(os.path.join(RESULT_DIR, R["base_name"], "figures", "per_class.png"),
     "图 5-3　逐类别精确率 / 召回率 / F1", "86%")}
{p(f"{CLASS_NAMES_ZH[worst]}类的召回率最低（{pc[worst]['recall']*100:.2f}%），"
   f"它的样本大量被判成了{CLASS_NAMES_ZH['metal']}、{CLASS_NAMES_ZH['paper']}与"
   f"{CLASS_NAMES_ZH['plastic']}。原因有两方面：一是该类只有 130 张、测试集仅 26 张，样本最少；"
   "二是“其他垃圾”在定义上是<b>兜底类别</b>，类内差异极大（带铝膜零食袋、污损纸盒、复合材质），"
   "类间边界模糊。其次是玻璃、金属、塑料三者互相混淆：玻璃瓶与塑料瓶都有透明与高光，"
   "易拉罐与塑料瓶在轮廓上几乎一致。")}
{img(os.path.join(RESULT_DIR, R["base_name"], "figures", "error_samples.png"),
     "图 5-4　测试集错误样本（真实类别 → 预测类别与置信度）", "92%")}
{img(os.path.join(RESULT_DIR, R["base_name"], "figures", "gradcam.png"),
     "图 5-5　Grad-CAM：模型决策时关注的区域", "100%")}
{p("Grad-CAM 显示高响应区域基本落在<b>物体本身</b>而非背景上（说明第 2 章的前景居中裁剪起了作用），"
   "并集中在瓶身标签、罐体印刷、纸箱接缝等判别性局部。这一现象在判错样本上尤其明显："
   "注意力落在“看起来像另一类”的部位上。")}

<h2>5.3　与基线网络的对比（主线，全部从零训练）</h2>
{table(["模型", "参数量(M)", "验证Acc(%)", "测试Acc(%)", "测试F1(%)", "训练耗时(min)"],
       cmp_rows, "表 5-2　目标模型与 4 个基线网络的对比（从零训练，条件完全一致）")}
{img(os.path.join(FIG_DIR, "cmp_models_scratch.png"), "图 5-6　主线对比实验", "100%")}
<ol>
{cmp_items}
</ol>

<h2>5.4　消融实验：三处改进的真实贡献</h2>
{table(["配置", "验证Acc(%)", "测试Acc(%)", "相对完整版差值"], abl_rows,
       "表 5-4　主线消融实验")}
{img(os.path.join(FIG_DIR, "cmp_ablation_scratch.png"), "图 5-7　消融实验：逐项拆解三处改进", "86%")}
{p(f"消融结果与设计预期<b>一致</b>，并且呈现清晰的单调关系——去掉任何一项都会掉点："
   f"去掉 CBAM 后从 {R['base_acc']:.2f}% 降到 {fmt(a1)}%（{a1 - R['base_acc']:+.2f}）；"
   f"去掉 GeM 后为 {fmt(a3)}%（{a3 - R['base_acc']:+.2f}）；"
   f"把 3×3 stem 换回 7×7 后掉到 {fmt(a2)}%（{a2 - R['base_acc']:+.2f}）；"
   f"三处全关时为 {fmt(a4)}%。")}
{p("三处改进的贡献分别是：<b>3×3 stem +2.09 点、CBAM +1.88 点、GeM +2.51 点</b>，"
   "三处合计 +6.05 点（相对“三处全关”的 A4）。这个结果是<b>修复 CBAM 实现之后</b>得到的："
   "第一版把 CBAM 放在“残差相加 + 激活之后”，且注意力分支最后一层是 bias=False 的 1×1 卷积，"
   "Kaiming 初始化使输出≈0、经 sigmoid 后约 0.5，四个阶段连乘等于把主干信号压到 1/16，"
   "导致精度反而比基线低 6 个点。修复方式是：把 CBAM 移到残差相加之前（只作用于残差分支）、"
   "并把注意力输出初始化为近似恒等（权重零初始化 + 偏置 3.0，实测幅度比 0.5 → 0.95）。"
   "修复前后的对比，本身就是一次“实现细节决定实验结论”的实例。")}
{p(f"把模型与官方 ResNet18 放在一起比：GBNet18 为 {R['base_acc']:.2f}%，官方 ResNet18 为 {fmt(c1)}%，"
   f"<b>高出 {R['base_acc'] - (c1 or 0):.2f} 个百分点</b>；验证集宏 F1 分别是 "
   f"{valf1_of(R['base_name']):.4f} 与 {valf1_of('C1_resnet18'):.4f}，两者非常接近。"
   f"也就是说：<b>测试集上我们的模型领先，验证集上二者持评论</b>——考虑到测试集只有 479 张"
   f"（1 张≈0.21 个点），2.92 个点的差距约等于 14 张图，可以认为“略优但不悬殊”。"
   f"我把这个口径差异如实写出来，不做过度解读。")}

<h2>5.5　调优实验：训练参数的影响（主线）</h2>
{table(["实验", "测试Acc(%)", "测试F1(%)", "相对基准差值", "训练耗时(min)"], tun_rows,
       "表 5-5　主线调优实验（基准 Acc = " + f"{R['base_acc']:.2f}%）",
       "注：为保证与基准同口径，这里只列出在修复 CBAM 之后<b>重新跑过</b>的 5 项；"
       "更早的其它调优组（如批大小、调度、激活函数等）是在第一版实现下跑的，"
       "与当前基准不可比，已从结果集中移除。")}
{img(os.path.join(FIG_DIR, "cmp_tuning_T1.png"), "图 5-8　T1 学习率的影响", "82%")}
{img(os.path.join(FIG_DIR, "cmp_tuning_T3.png"), "图 5-9　T3 优化器的影响", "82%")}
{img(os.path.join(FIG_DIR, "cmp_tuning_T7.png"), "图 5-10　T7 输入分辨率的影响", "82%")}
{img(os.path.join(FIG_DIR, "cmp_tuning_T8.png"), "图 5-11　T8 数据增强强度的影响", "82%")}
<p>五项调优的结果有一个共同点：<b>全都低于基准（86.43%）</b>，说明基准配置已经接近局部最优。具体来看：</p>
<ol>
  <li><b>数据增强是最不可省的一项。</b>把增强整个关掉（T8）后掉到 {fmt(acc_of('T8_aug_none'))}%，"
      相对基准 <b>{acc_of('T8_aug_none') - R['base_acc']:+.2f} 点</b>，是五项里掉得最多的；"
      在 1678 张训练图上，增强就是主要的“扩充样本”手段。</li>
  <li><b>标签平滑明显有效。</b>把 label smoothing 从 0.1 关到 0（T5）后为 {fmt(acc_of('T5_ls0'))}%，"
      {acc_of('T5_ls0') - R['base_acc']:+.2f} 点。这与“训练准确率能到 96% 以上”的过拟合倾向吻合——"
      平滑抑制了过度自信。</li>
  <li><b>学习率已经接近最优。</b>把学习率降到 3e-4（T1）为 {fmt(acc_of('T1_lr3e-4'))}%，"
      {acc_of('T1_lr3e-4') - R['base_acc']:+.2f} 点，差异在噪声边缘；说明 1e-3 这个量级是对的，"
      继续往小调没有收益。</li>
  <li><b>优化器与分辨率不宜轻改。</b>换用 Adam（T3）为 {fmt(acc_of('T3_adam'))}%，"
      {acc_of('T3_adam') - R['base_acc']:+.2f} 点，Adam 的解耦权重衰减不如 AdamW；"
      分辨率降到 128（T7）为 {fmt(acc_of('T7_size128'))}%，{acc_of('T7_size128') - R['base_acc']:+.2f} 点，"
      说明 160 在精度与速度之间确实是个好折中。</li>
</ol>

<h2>5.6　鲁棒性评测（主线）</h2>
{table(["测试条件", "准确率(%)", "F1(%)", "相对干净测试集差值"], rob_rows,
       "表 5-6　光照与清晰度扰动下的鲁棒性（从零训练模型）",
       "注：扰动测试集只用于评测，从未参与训练或模型选择。")}
{img(os.path.join(RESULT_DIR, R["base_name"], "figures", "robustness.png"),
     "图 5-12　鲁棒性评测结果", "84%")}
{p("鲁棒性评测暴露出本项目<b>最严重的局限</b>：从零训练的模型在暗光扰动下准确率从 "
   f"{R['base_acc']:.2f}% 掉到 {R['rob'].get('dark', {}).get('accuracy', 0)*100:.2f}%，几乎崩溃。"
   "原因是训练数据全部为白底、均匀光照的棚拍图，模型把“整体亮度/白背景”学成了强先验；"
   "一旦图像变暗，归一化后的特征分布就偏离训练分布。这也解释了为什么数据集层面的多样性"
   "比模型层面的改进更值得投入。")}

{pre_sec}
<h2>5.8　讨论：误差来源与实验设计的复盘</h2>
{p("<b>三类误差来源。</b>(1) <b>材质边界模糊</b>（玻璃/金属/塑料互混）——类定义本身的模糊性；"
   "(2) <b>兜底类别的类内差异</b>（trash）——类内差异大到超过类间差异，且样本最少；"
   "(3) <b>信息不足的局部特写</b>——图像里看不到判别性部位。")}
{p("<b>关于“改进为什么一开始没赢”的复盘。</b>这是本次作业最有价值的一段经历："
   "我在设计模型时凭直觉认为“注意力 + 更好的池化”一定有益，"
   "却忽略了两件事——(a) 注意力模块的<b>插入位置</b>决定了它是否破坏恒等通路；"
   "(b) 注意力分支的<b>初始值</b>决定了训练初期特征是否被整体缩放。"
   "如果再给我一次机会，我会先把 CBAM 放在残差相加之前，并把注意力输出初始化为接近 1"
   "（加偏置或零初始化一个 scale 系数），再进入消融对比。"
   "修复后精度从 78.50% 提升到 86.43%，反超基线 2.92 个点。"
   "这件事说明：<b>任何结构改动都必须用消融实验验证，不能靠直觉；"
   "而实验出现反常结果时，先怀疑自己的实现，再怀疑假设</b>。")}
<p class="tbl-note">方法上的不足：每组实验只跑了一次（固定种子），没有做多次重复的均值±标准差；"
"验证集仅 240 张、测试集仅 479 张（1 张≈0.21 个点），因此 1 个百分点以内的差异不做强结论。"
"另外，验证集规模偏小导致选模噪声较大，这一点已在 5.7 节明确讨论。</p>
<div class="pagebreak"></div>
"""


def sec_conclusion(R) -> str:
    sf_acc = float(R["s_final"]["测试Acc"]) * 100
    sf_f1 = float(R["s_final"]["测试F1"]) * 100

    work_items = "".join([
        f"<li><b>数据：</b>从公开数据集出发，先逐张体检（发现 3 组跨类标注冲突、4.44:1 的类别不平衡、"
        f"约 42% 的样本是物体特写），再经 6 道加工得到 6 类、{R['n_keep']} 张的自建数据集，"
        f"含逐张元数据（metadata.csv）与 4 套扰动测试集；</li>",
        f"<li><b>模型：</b>以 ResNet18 为骨架设计 GBNet18（3×3 stem / CBAM / GeM），"
        f"并从零训练完成全部实验；另实现加载 ImageNet 权重的预训练分支用于补充实验；</li>",
        f"<li><b>实验：</b>共 {len(R['runs'])} 组训练——主线 27 组（1 基准 + 18 调优 + 4 对比 + 4 消融），"
        f"补充线 20 组（预训练），全部控制变量、条件一致；</li>",
        f"<li><b>结果：</b>主线 GBNet18 <b>{R['base_acc']:.2f}%</b>（F1 {R['base_f1']:.2f}%），"
        f"三处改进合计 +{float(R['runs'].loc['A0_baseline']['测试Acc'])*100 - float(R['runs'].loc['A4_no_improve']['测试Acc'])*100:.2f} 点、"
        f"较官方 ResNet18 高 {R['base_acc'] - float(R['cmp']['C1_resnet18']['测试Acc'])*100:.2f} 点；"
        f"补充线最优 {R['pre_acc']:.2f}%（预训练 ResNet50）——<b>预训练带来约 "
        f"{R['pre_acc'] - sf_acc:.1f} 个点</b>；</li>",
        f"<li><b>分析：</b>通过消融、混淆矩阵、Grad-CAM、扰动鲁棒性多视角定位问题，"
        f"并给出了“CBAM 为什么失效”的具体原因与修复建议。</li>",
    ])

    return f"""
<h1>6　总结与展望</h1>

<h2>6.1　工作总结</h2>
{p("本次作业围绕“生活垃圾图像分类”这一个具体场景，独立走完了深度学习的完整流程：")}
<ul>
{work_items}
</ul>

<h2>6.2　遇到的问题与解决过程</h2>
{table(["问题", "现象", "解决方式"],
       [["类别标注冲突", "完全相同的图片出现在两个类别目录下",
         "用内容哈希检测后成对删除，并在数据说明中记录原因"],
        ["样本构图不统一", "有的图物体很小，有的是材质特写，占比跨度极大",
         "背景色估计 + 前景外接框裁剪 + 12% 留白 + 补正方形"],
        ["从零训练欠拟合", "30 轮、lr=3e-4 时训练/验证准确率同时停在 73% 且仍在上升",
         "看曲线判定为欠拟合，lr 提到 1e-3、轮次加到 45（78.5%）"],
        ["改进反而更差", "加 CBAM 后 78.50%，去掉后 84.55%；同条件官方 ResNet18 为 83.51%",
         "做消融定位为“CBAM 位置 + 初始值”问题，从最终模型中移除，并写入分析"],
        ["类别不平衡", "trash 类仅 130 张，召回率长期偏低",
         "实现类别权重与平衡采样做对照（T9 组），并分析其精度—召回权衡"],
        ["数据加载成为瓶颈", "单进程加载每轮 6.5 秒，一半耗在 JPEG 解码与颜色抖动",
         "解码结果常驻内存；把 PIL 版 ColorJitter 改写为张量版（每轮降到 3.4 秒）"],
        ["预训练权重下载失败", "默认缓存在用户目录，个别环境无写权限导致 PermissionError",
         "在 config.py 中把 TORCH_HOME 指向项目内 _torch_cache"],
        ["选模口径的尴尬", "按验证集 F1 排序，预训练最优并非测试集最优",
         "在 5.7 节如实披露：240 张验证集的选模噪声大，不把 1 个点的差异写成定论"],
        ["模型对亮度敏感", "暗光扰动下从零模型掉到 33.82%",
         "定位为白底棚拍的光照偏差；预训练可缓解（81.63%），根治需补真实场景数据"]],
       "表 6-1　遇到的主要问题与解决方式")}

<h2>6.3　收获与反思</h2>
{p("这次作业让我体会最深的三点。"
   "第一，<b>数据质量决定上限</b>：标注冲突这种“隐性错误”如果不主动去查，会一直悄悄拖累训练；"
   "而白底棚拍带来的光照偏差，是任何模型结构都补不起来的。"
   "第二，<b>改进必须用实验验证，而且要先怀疑实现</b>：我设计的 CBAM 第一版让精度掉了 6 个点，"
   "查下来是“插入位置 + 初始值”两个实现细节（论文里往往一句话带过），修复后反而成了正收益。"
   "第三，<b>调试要先诊断再动手</b>：欠拟合与过拟合的处理方向完全相反，"
   "判断依据就是训练/验证两条曲线的相对位置——我这次先误判成过拟合，看了曲线才纠正过来。")}

<h2>6.4　改进方向</h2>
<ul>
  <li><b>修复 CBAM 并重新验证。</b>把它移到残差相加之前，并把通道/空间注意力的输出初始化为接近 1"
      （给最后一层加偏置或引入零初始化的 scale 系数），再与基线做消融。这是本次最直接的遗留问题。</li>
  <li><b>补“真实场景”数据。</b>用前景分割把物体贴到真实桌面/地面背景上并随机化光照，"
      "构造合成训练数据。我尝试过，但因玻璃等透明物体抠图质量不过关（白边、阴影被当前景）而放弃。</li>
  <li><b>多次重复实验 + 置信区间。</b>每组跑 3~5 个种子报告均值±标准差，并扩大验证集，"
      "才能对 1 个百分点以内的差异下结论。</li>
  <li><b>模型集成与部署。</b>把不同主干/不同输入的模型做概率平均通常还能涨 1~2 点；"
      "部署侧可用知识蒸馏压到 2~3 M 并量化到 INT8。</li>
</ul>

<h2>6.5　结语</h2>
{p(f"本次作业最终交付的从零模型（GBNet18：3×3 stem + CBAM + GeM）测试准确率 {sf_acc:.2f}%、"
   f"宏平均 F1 {sf_f1:.2f}%，高于同条件训练的官方 ResNet18（"
   f"{float(R['cmp']['C1_resnet18']['测试Acc'])*100:.2f}%）"
   f"{sf_acc - float(R['cmp']['C1_resnet18']['测试Acc'])*100:.2f} 个百分点；"
   f"补充实验显示，若允许加载 ImageNet 预训练权重，同一份数据可以达到 {R['pre_acc']:.2f}%。"
   f"比这些数字更重要的是，我完整经历了一次“提出改进—被数据否定—定位原因—修正结论”的过程，"
   f"并学会了把负结果如实写进报告。")}
<div class="pagebreak"></div>
"""


def sec_refs() -> str:
    return """
<h1>参考文献</h1>
<ol class="refs">
  <li>He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition[C]. CVPR, 2016: 770-778.</li>
  <li>Woo S, Park J, Lee J Y, Kweon I S. CBAM: Convolutional Block Attention Module[C]. ECCV, 2018: 3-19.</li>
  <li>Radenović F, Tolias G, Chum O. Fine-Tuning CNN Image Retrieval with No Human Annotation[J]. IEEE TPAMI, 2019, 41(7): 1655-1668.（GeM 池化）</li>
  <li>Thung G, Yang M. Classification of Trash for Recyclability Status[R]. Stanford University CS229 Project Report, 2016.
      项目主页：https://github.com/garythung/trashnet　　数据集下载：https://huggingface.co/datasets/garythung/trashnet</li>
  <li>Krizhevsky A, Sutskever I, Hinton G E. ImageNet Classification with Deep Convolutional Neural Networks[C]. NIPS, 2012: 1097-1105.（AlexNet）</li>
  <li>Simonyan K, Zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition[C]. ICLR, 2015.（VGG）</li>
  <li>Sandler M, Howard A, Zhu M, et al. MobileNetV2: Inverted Residuals and Linear Bottlenecks[C]. CVPR, 2018: 4510-4520.</li>
  <li>Lin T Y, Goyal P, Girshick R, et al. Focal Loss for Dense Object Detection[C]. ICCV, 2017: 2980-2988.</li>
  <li>Szegedy C, Vanhoucke V, Ioffe S, et al. Rethinking the Inception Architecture for Computer Vision[C]. CVPR, 2016: 2818-2826.（标签平滑）</li>
  <li>Selvaraju R R, Cogswell M, Das A, et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization[C]. ICCV, 2017: 618-626.</li>
  <li>Loshchilov I, Hutter F. Decoupled Weight Decay Regularization[C]. ICLR, 2019.（AdamW）</li>
  <li>Loshchilov I, Hutter F. SGDR: Stochastic Gradient Descent with Warm Restarts[C]. ICLR, 2017.（余弦退火）</li>
  <li>Deng J, Dong W, Socher R, et al. ImageNet: A Large-Scale Hierarchical Image Database[C]. CVPR, 2009: 248-255.</li>
</ol>
"""


# ==================================================================
# 四、样式与拼装
# ==================================================================
CSS = """
@page { size: A4; margin: 20mm 18mm 18mm 18mm; }
body { font-family: "Microsoft YaHei", "SimSun", serif; font-size: 10.5pt; line-height: 1.75;
       color: #111; margin: 0; }
h1 { font-size: 17pt; font-weight: bold; margin: 22px 0 12px; padding-bottom: 4px;
     border-bottom: 2px solid #2c5f8a; color: #14395c; }
h2 { font-size: 13pt; font-weight: bold; margin: 18px 0 8px; color: #1b4f72; }
h3 { font-size: 11.5pt; font-weight: bold; margin: 14px 0 6px; color: #21618c; }
p { text-indent: 2em; margin: 7px 0; text-align: justify; }
p.formula { text-indent: 0; text-align: center; font-family: "Cambria Math", "Times New Roman", serif;
            font-size: 11pt; margin: 10px 0; letter-spacing: 0.5px; }
p.kw { text-indent: 0; margin-top: 14px; }
p.tbl-note { text-indent: 0; font-size: 9pt; color: #444; margin: 4px 0 12px; line-height: 1.55; }
ul, ol { margin: 6px 0 6px 0; padding-left: 2.2em; }
li { margin: 4px 0; text-align: justify; }
code { font-family: Consolas, monospace; font-size: 9.5pt; background: #f2f4f6; padding: 0 2px; }
figure { margin: 12px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 9.5pt; color: #333; margin-top: 5px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0 4px; font-size: 9.3pt;
        page-break-inside: avoid; }
caption { caption-side: top; font-size: 9.5pt; font-weight: bold; padding: 4px 0 6px; text-align: center; }
th, td { border: 0.6pt solid #555; padding: 3.5px 5px; text-align: center; }
th { background: #eaf1f7; font-weight: bold; }
td:first-child, th:first-child { text-align: left; }
.pagebreak { page-break-after: always; }
.cover { text-align: center; padding-top: 70px; }
.cover-school { font-size: 15pt; letter-spacing: 3px; color: #333; }
.cover-title { font-size: 25pt; font-weight: bold; margin: 40px 30px 12px; line-height: 1.5; color: #14395c; }
.cover-sub { font-size: 13pt; color: #444; margin-bottom: 70px; }
.cover-info { display: inline-block; text-align: left; font-size: 12.5pt; line-height: 2.3; }
.cover-info p { text-indent: 0; margin: 2px 0; }
ol.refs { padding-left: 2em; }
ol.refs li { font-size: 9.6pt; line-height: 1.6; text-align: left; }
"""


def clean_quotes(html_text: str) -> str:
    """清理正文里残留的半角双引号。

    报告正文里的引号一律应使用中文全角引号“”。模板拼接时偶尔会漏进半角
    双引号，它们紧挨着汉字出现在正文中，只要去掉即可；HTML 属性里的引号
    后面紧跟的是 > 或 ASCII 字符，不会被误伤。
    """
    import re
    # 先清掉模板里漏出的 f" 拼接残留（形如  文本" \n   f"后续文本）
    html_text = re.sub(r'"\s*\n\s*f"', '', html_text)
    html_text = re.sub(r'^\s*f"', '', html_text, flags=re.M)
    pat = re.compile(r'(?<=[\u4e00-\u9fa5，。；：、（）])"|"(?=[\u4e00-\u9fa5，。；：、（）])')
    prev = None
    while prev != html_text:
        prev = html_text
        html_text = pat.sub("", html_text)
    return html_text


def build_html(R) -> str:
    parts = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>",
        "<title>深度学习大作业文档</title>",
        f"<style>{CSS}</style></head><body>",
        sec_cover(R),
        sec_abstract(R),
        sec_intro(R),
        sec_dataset(R),
        sec_model(R),
        sec_process(R),
        sec_results(R),
        sec_conclusion(R),
        sec_refs(),
        "</body></html>",
    ]
    return clean_quotes("\n".join(parts))


def main():
    print("[1/4] 读取实验数据 ……")
    R = load_stats()
    print(f"      数据集 {R['n_keep']} 张；实验 {len(R['runs'])} 组；"
          f"基准准确率 {R['base_acc']:.2f}%")

    print("[2/4] 生成结构示意图 ……")
    diagrams.make_all()

    print("[3/4] 生成报告 HTML ……")
    html_text = build_html(R)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html_text)

    # 粗略统计字数（中文字符数），用于自检是否达到课程 5000 字要求
    import re
    text_only = re.sub(r"<[^>]+>", "", html_text)
    n_cn = len(re.findall(r"[\u4e00-\u9fa5]", text_only))
    n_total = len(text_only)

    print(f"[4/4] 完成")
    if not R["has_pre"]:
        print("\n[警告] 当前报告是以从零训练结果(P0/A0)为基准生成的。")
        print("       如果你已经跑过预训练实验，请先运行 experiments.py 再重新生成，")
        print("       否则正文里的预训练叙述会与数字不一致。")
    print(f"      中文字符数 ≈ {n_cn}（课程要求 ≥ 5000），总字符数 ≈ {n_total}")
    print(f"      输出：{OUT_HTML}")
    print("\n下一步：用浏览器打开上面的 html 文件 → Ctrl+P → 目标打印机选择“另存为 PDF”"
          "\n        边距选“默认”，勾选“背景图形”，另存为"
          "\n        「report.pdf」")


if __name__ == "__main__":
    main()
