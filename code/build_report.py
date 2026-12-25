"""Generate 5 SCI-style academic figures and the complete 8-section course report (DOCX + TXT)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from skimage.feature import hog, local_binary_pattern

from dataset import DATASET_SPECS, SEED, load_public_dataset
from train_and_eval import MODEL_ORDER

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})

SHORT_NAMES = {
    "raw_pca_lsvm": "Raw+PCA\nLSVM",
    "lbp_rf": "LBP\nRF",
    "gabor_et": "Gabor\nET",
    "hog_knn": "HOG\nk-NN",
    "hog_lsvm": "HOG\nLSVM",
    "ablation_mshl_lsvm": "MS-HL\nLSVM",
    "ablation_mshl_rbfsvm": "MS-HL\nRBF-SVM",
    "proposed_mshl_fdr_svm": "MS-HL-FDR\n(本文)",
}


def generate_figures(data_dir: Path, figures_dir: Path, summary: Dict) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: Classic handcrafted visual content features visualization
    mnist_splits, _ = load_public_dataset("mnist", data_dir, SEED)
    opt_splits, _ = load_public_dataset("optdigits", data_dir, SEED)
    sample_imgs = [
        ("MNIST 示例 (手写数字)", mnist_splits["test"][0][0]),
        ("UCI OptDigits 示例 (光学数字)", opt_splits["test"][0][0]),
    ]
    kern = cv2.getGaborKernel((9, 9), sigma=2.4, theta=np.pi / 4, lambd=6.0, gamma=0.5, psi=0.0, ktype=cv2.CV_32F)
    fig, axes = plt.subplots(2, 4, figsize=(9.0, 4.6))
    col_titles = ["原始灰度图像", "HOG 方向梯度可视化", "Uniform-LBP 局部纹理", "Gabor 频域滤波响应"]
    for r, (row_lbl, img) in enumerate(sample_imgs):
        _, hog_vis = hog(img, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2), visualize=True)
        lbp_vis = local_binary_pattern(img, P=8, R=1, method="uniform")
        gabor_vis = np.abs(cv2.filter2D(img.astype(np.float32) / 255.0, cv2.CV_32F, kern))
        for c, (vis, cmap) in enumerate([(img, "gray"), (hog_vis, "inferno"), (lbp_vis, "viridis"), (gabor_vis, "magma")]):
            ax = axes[r, c]
            ax.imshow(vis, cmap=cmap)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(row_lbl, fontsize=9, fontweight="bold")
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("经典非深度学习视觉内容特征提取直观可视化（形状梯度、局部微纹理与频域响应）", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_visualization.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Dual-dataset test accuracy comparison across all 8 models
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    bar_colors = ["#64748B", "#64748B", "#64748B", "#64748B", "#475569", "#3B82F6", "#2563EB", "#DC2626"]
    for ax, ds_name in zip(axes, ("mnist", "optdigits")):
        models = summary["datasets"][ds_name]["models"]
        n_te = summary["datasets"][ds_name]["manifest"]["used_test_size"]
        accs = [models[m]["test_accuracy"] * 100 for m in MODEL_ORDER]
        x = np.arange(len(MODEL_ORDER))
        bars = ax.bar(x, accs, color=bar_colors, width=0.62)
        ax.bar_label(bars, fmt="%.2f", padding=2.5, fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_NAMES[m] for m in MODEL_ORDER], fontsize=7.5)
        ax.set_ylabel("测试集准确率 (%)")
        ax.set_ylim(min(accs) - 8, 102.5)
        ax.set_title(f"{DATASET_SPECS[ds_name]['display_name']} 测试集准确率对比 (N={n_te})", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "dataset_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Step-by-step ablation progression
    ab_ids = ["hog_lsvm", "ablation_mshl_lsvm", "ablation_mshl_rbfsvm", "proposed_mshl_fdr_svm"]
    ab_labels = ["单尺度HOG\n+LSVM", "+多尺度HOG+LBP\n+LSVM", "+RBF非线性核\n(未加权)", "+FDR判别加权\n+PCA(本文)"]
    x = np.arange(len(ab_ids))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    m_vals = [summary["datasets"]["mnist"]["models"][m]["test_accuracy"] * 100 for m in ab_ids]
    f_vals = [summary["datasets"]["optdigits"]["models"][m]["test_accuracy"] * 100 for m in ab_ids]
    b1 = ax.bar(x - w / 2, m_vals, w, label="MNIST 测试准确率 (%)", color="#1D4ED8")
    b2 = ax.bar(x + w / 2, f_vals, w, label="UCI OptDigits 测试准确率 (%)", color="#EA580C")
    ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=8.2, fontweight="bold")
    ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=8.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(ab_labels, fontsize=8.8)
    ax.set_ylim(75, 103)
    ax.set_ylabel("准确率 (%)")
    ax.set_title("消融实验：多尺度互补特征、非线性核与解析式 FDR 加权逐项贡献分析", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "ablation_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Confusion matrices of proposed MS-HL-FDR on both datasets
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5))
    for ax, ds_name in zip(axes, ("mnist", "optdigits")):
        cm = np.asarray(summary["datasets"][ds_name]["models"]["proposed_mshl_fdr_svm"]["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        classes = DATASET_SPECS[ds_name]["classes"]
        short_cls = [c[:7] for c in classes]
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(short_cls, rotation=40, ha="right", fontsize=7.5)
        ax.set_yticklabels(short_cls, fontsize=7.5)
        ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
        ax.set_title(f"{DATASET_SPECS[ds_name]['display_name']} 混淆矩阵（行归一化 %）", fontweight="bold")
        for i in range(10):
            for j in range(10):
                val = cm_norm[i, j]
                if val >= 2.0 or i == j:
                    ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6.8,
                            color="white" if val > 55 else "#1E293B")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrices.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Accuracy vs Total Inference Latency (ms/img) on MNIST
    fig, ax = plt.subplots(figsize=(7.8, 3.9))
    f_models = summary["datasets"]["mnist"]["models"]
    for idx, mid in enumerate(MODEL_ORDER):
        r = f_models[mid]
        c = "#DC2626" if mid == "proposed_mshl_fdr_svm" else ("#2563EB" if r["group"] == "ablation" else "#475569")
        sz = 130 if mid == "proposed_mshl_fdr_svm" else 75
        ax.scatter(r["total_ms_per_img"], r["test_accuracy"] * 100, s=sz, color=c, alpha=0.9, edgecolors="#0F172A")
        ax.annotate(
            SHORT_NAMES[mid].replace("\n", " "),
            (r["total_ms_per_img"], r["test_accuracy"] * 100),
            textcoords="offset points", xytext=(6, 4), fontsize=8,
        )
    ax.set_xlabel("单图端到端推理耗时：特征提取 + 分类 (ms/img) ← 越左越快")
    ax.set_ylabel("MNIST 测试准确率 (%) ↑ 越高越准")
    ax.set_title("经典视觉内容模型：MNIST 分类精度与 CPU 单图推理耗时权衡", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "accuracy_vs_latency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# --- DOCX Styling Helpers ---
def _set_cell_bg(cell, fill_hex: str):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def _set_cell_margins(cell, top=65, bottom=65, left=95, right=95):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val)); node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table):
    table._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="8" w:space="0" w:color="1E3A5F"/>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1E3A5F"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )


def build_report(figures_dir: Path, summary: Dict) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.82); sec.bottom_margin = Inches(0.82)
        sec.left_margin = Inches(0.88); sec.right_margin = Inches(0.88)

    normal = doc.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    normal.font.size = Pt(10.2)

    txt_lines: List[str] = []

    def add_title(t: str):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(3)
        r = p.add_run(t); r.bold = True; r.font.size = Pt(16.5); r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
        txt_lines.append(t)

    def add_subtitle(t: str):
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(7)
        r = p.add_run(t); r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        txt_lines.append(t); txt_lines.append("")

    def add_h1(t: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(13); p.paragraph_format.space_after = Pt(5); p.paragraph_format.keep_with_next = True
        p._p.get_or_add_pPr().append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="1E3A5F"/></w:pBdr>'))
        r = p.add_run(t); r.bold = True; r.font.size = Pt(13); r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)
        txt_lines.append("\n" + t)

    def add_h2(t: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(3); p.paragraph_format.keep_with_next = True
        r = p.add_run(t); r.bold = True; r.font.size = Pt(10.8); r.font.color.rgb = RGBColor(0x1D, 0x4E, 0xD8)
        txt_lines.append("\n" + t)

    def add_p(t: str):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(4.5); p.paragraph_format.line_spacing = 1.32
        r = p.add_run(t); r.font.size = Pt(10.2); r.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
        txt_lines.append(t)

    def add_bullet(prefix: str, t: str):
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(3.2); p.paragraph_format.line_spacing = 1.28
        rb = p.add_run(prefix); rb.bold = True; rb.font.size = Pt(10.0); rb.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
        r = p.add_run(t); r.font.size = Pt(10.0); r.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
        txt_lines.append("- " + prefix + t)

    def add_table(headers: List[str], rows: List[List[str]], highlight_rows=None):
        highlight_rows = highlight_rows or set()
        tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(tbl)
        for i, h in enumerate(headers):
            c = tbl.rows[0].cells[i]; _set_cell_bg(c, "1E3A5F"); _set_cell_margins(c)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i > 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(h); r.bold = True; r.font.size = Pt(8.8); r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for ri, row in enumerate(rows):
            hl = ri in highlight_rows
            bg = "EFF6FF" if hl else ("F8FAFC" if ri % 2 == 1 else "FFFFFF")
            for ci, val in enumerate(row):
                c = tbl.rows[ri + 1].cells[ci]; _set_cell_bg(c, bg); _set_cell_margins(c, top=55, bottom=55, left=80, right=80)
                c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(0)
                r = p.add_run(val); r.bold = hl; r.font.size = Pt(8.8)
                r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F) if hl else RGBColor(0x1F, 0x29, 0x37)
        sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(2)
        txt_lines.append(" | ".join(headers))
        for row in rows:
            txt_lines.append(" | ".join(row))
        txt_lines.append("")

    def add_figure(filename: str, caption: str, width_in: float = 6.2):
        p_img = doc.add_paragraph(); p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(3); p_img.paragraph_format.space_after = Pt(2)
        p_img.add_run().add_picture(str(figures_dir / filename), width=Inches(width_in))
        p_cap = doc.add_paragraph(); p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_after = Pt(7)
        rc = p_cap.add_run(caption); rc.font.size = Pt(8.8); rc.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        txt_lines.append(f"[图] {caption} ({filename})")

    m_res = summary["datasets"]["mnist"]["models"]
    f_res = summary["datasets"]["optdigits"]["models"]
    m_prop = m_res["proposed_mshl_fdr_svm"]
    f_prop = f_res["proposed_mshl_fdr_svm"]
    m_hog = m_res["hog_lsvm"]
    f_hog = f_res["hog_lsvm"]

    # Header & Personal Information
    add_title("基于多尺度经典视觉内容特征与判别融合的图像分类方法研究")
    add_subtitle("Content-Based Image Classification via Multi-Scale Handcrafted Visual Descriptors and Fisher-Weighted Discriminative Fusion")

    info_tbl = doc.add_table(rows=3, cols=4)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(info_tbl)
    for ri, (k1, v1, k2, v2) in enumerate([
        ("课程名称", "计算机视觉", "任课教师", "王培娟"),
        ("姓　　名", "徐辉", "学　　号", "2026010085404015"),
        ("班　　级", "2026计算机研究生班", "提交日期", "2026年12月"),
    ]):
        cells = info_tbl.rows[ri].cells
        for ci, (txt, is_key) in enumerate([(k1, True), (v1, False), (k2, True), (v2, False)]):
            _set_cell_bg(cells[ci], "EFF6FF" if is_key else "FFFFFF")
            _set_cell_margins(cells[ci], top=60, bottom=60, left=95, right=95)
            cells[ci].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cells[ci].paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER if is_key else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(txt); r.bold = is_key; r.font.size = Pt(9.8)
            r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F) if is_key else RGBColor(0x11, 0x18, 0x27)
    sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(3)
    txt_lines.extend(["课程名称：计算机视觉 ｜ 任课教师：王培娟", "姓名：徐辉 ｜ 学号：2026010085404015", "班级：2026计算机研究生班 ｜ 提交日期：2026年12月", ""])

    # Abstract
    add_h1("Abstract（摘要）")
    add_p(
        "图像分类是计算机视觉的核心基础任务。尽管深度学习方法在大规模算力支撑下取得了广泛关注，但在算力受限、样本有限及强可解释性需求场景下，"
        "基于图像具体视觉内容（边缘梯度形状、局部微纹理与多方向频域响应）的经典计算机视觉方法依然具有不可替代的理论与工程价值。"
        "本研究完全摒弃深度学习神经网络，在 MNIST 与 UCI OptDigits 两个权威公开光学手写图像数据集上，系统对比了五类经典视觉内容特征与机器学习分类模型"
        "（Raw+PCA+LinearSVM、Spatial LBP+RandomForest、Gabor FilterBank+ExtraTrees、HOG+Cosine k-NN、HOG+LinearSVM），"
        "并针对单一内容特征表达片面及直接拼接存在高维噪声冗余的问题，提出了一种非深度学习改进模型 MS-HL-FDR（多尺度 HOG 与空间分块 Uniform-LBP 互补融合 + 解析式 Fisher 判别比自适应加权 + PCA 压缩 + RBF-SVM）。"
    )
    add_p(
        f"在严格分层划分与验证集选参协议下，本文提出的 MS-HL-FDR 模型在两个公开数据集上均取得全场最高分类性能："
        f"在 MNIST（6,000 训练 / 1,000 验证 / 10,000 官方测试）上测试准确率达到 {m_prop['test_accuracy']*100:.2f}%（宏平均 F1 为 {m_prop['macro_f1']*100:.2f}%），较经典单尺度 HOG+LinearSVM 基线（{m_hog['test_accuracy']*100:.2f}%）提升 {(m_prop['test_accuracy']-m_hog['test_accuracy'])*100:+.2f} 个百分点；"
        f"在低分辨率采集的 UCI OptDigits（1,000 训练 / 250 验证 / 547 测试）上测试准确率达到 {f_prop['test_accuracy']*100:.2f}%（宏平均 F1 为 {f_prop['macro_f1']*100:.2f}%），较 HOG+LinearSVM（{f_hog['test_accuracy']*100:.2f}%）提升 {(f_prop['test_accuracy']-f_hog['test_accuracy'])*100:+.2f} 个百分点，"
        f"同时将融合特征维度由 {m_prop['raw_feature_dim']} 维压缩至 {m_prop['effective_dim']} 维，显著降低了非线性核推理开销。"
    )

    # Keywords
    add_h1("Keywords（关键词）")
    add_p("图像分类（Image Classification）；经典计算机视觉（Classic Computer Vision）；方向梯度直方图（HOG）；局部二值模式（LBP）；Gabor 滤波；Fisher 判别比加权（FDR）；支持向量机（SVM）；消融实验")

    # 1. Introduction
    add_h1("1. Introduction（引言）")
    add_p(
        "图像内容理解与自动分类是工业外观质检、文档光学识别、医学显微影像分型及轻量化边缘视觉感知的核心环节。"
        "传统计算机视觉范式通过显式数学算子直接刻画图像的底层与中层视觉内容——例如梯度方向分布（刻画边缘与形状轮廓）、局部邻域灰度序关系（刻画表面微纹理）以及多尺度频域能量（刻画周期性与方向性纹理），"
        "再配合统计机器学习分类器完成判别决策。这类方法无需 GPU 集群，特征物理含义清晰，具备良好的小样本泛化能力与确定性可复现性。"
    )
    add_p(
        "然而，经典视觉内容分类在实践中面临两项核心挑战：(1) 单一视觉特征难以兼顾不同类型图像的内容属性——例如手写数字依赖全局几何笔画结构，而服饰图像同时依赖廓形边缘与布料纹理细节；"
        "(2) 简单将多种手工特征直接串联拼接会导致特征维度骤增，其中大量背景平坦区域与弱相关维度不仅稀释欧氏/核空间距离度量，还会大幅拖慢非线性支持向量机的推理速度。"
        "针对上述问题，本文在两个经典公开基准上全面横向评测五类经典视觉模型，并提出结合多尺度互补特征与解析式 Fisher 判别比（FDR）自适应加权的改进框架，通过严格消融验证每项设计的真实贡献。"
    )

    # 2. Related Works
    add_h1("2. Related Works（相关工作）")
    add_bullet("梯度与形状内容特征（HOG）：",
               "Dalal 与 Triggs (CVPR 2005) 提出的方向梯度直方图（HOG）通过统计局部单元内的梯度方向分布并进行块级 L2-Hys 归一化，对局部几何与光照变化具备优异鲁棒性，成为目标识别与分类的里程碑特征 [1]。")
    add_bullet("局部微纹理内容特征（Uniform-LBP）：",
               "Ojala 等人 (IEEE TPAMI 2002) 提出的等价模式局部二值模式（Uniform LBP）通过比较中心像素与圆形邻域像素的灰度大小关系编码微纹理结构，具备单调灰度不变性与极低计算复杂度 [2]。")
    add_bullet("多尺度多方向频域特征（Gabor 滤波器组）：",
               "Daugman 及后续研究者证明二维 Gabor 滤波器在空域与频域同时达到最小联合不确定性，模拟生物视觉皮层简单细胞的方向与频率选择性，广泛应用于纹理与细粒度视觉分析 [3]。")
    add_bullet("经典统计分类器与判别特征选择：",
               "支持向量机（SVM，Cortes & Vapnik 1995）通过最大间隔准则与核技巧在高维特征空间构建最优超平面 [4]；随机森林与极端随机树（Breiman 2001）通过集成决策树降低方差 [5]；Fisher 线性判别准则则提供了无需迭代反向传播的解析式类间/类内方差比度量 [6]。")

    # 3. Methodology
    add_h1("3. Methodology（方法论）")
    add_h2("3.1 五类经典非深度学习视觉内容基线")
    add_table(
        ["模型标识", "视觉内容特征表征", "特征维度", "经典分类器", "物理刻画侧重点"],
        [
            ["Raw + PCA + LinearSVM", "归一化原始灰度 + PCA 子空间", "784 → 128", "Linear SVM", "全局亮度与主成分外观基线"],
            ["Spatial LBP + RF", "2×2 分块多半径 Uniform-LBP (R=1,2)", "112", "Random Forest", "局部邻域微纹理分布"],
            ["Gabor + ExtraTrees", "4方向×3尺度 Gabor 能量均值/标准差", "96", "Extra-Trees", "多方向频域响应纹理"],
            ["HOG + Cosine k-NN", "单尺度 HOG (cell=7×7, 9 bins)", "324", "Cosine k-NN", "边缘梯度方向 + 非参数近邻"],
            ["HOG + LinearSVM", "单尺度 HOG (cell=7×7, 9 bins)", "324", "Linear SVM", "经典 Dalal-Triggs 形状判别"],
        ],
    )
    add_figure("feature_visualization.png", "图 1：MNIST 与 UCI OptDigits 样本的经典手工视觉内容特征（HOG 梯度、Uniform-LBP 纹理、Gabor 频域响应）可视化", 6.2)

    add_h2("3.2 本文创新改进：MS-HL-FDR 互补融合与解析判别加权框架")
    add_p(
        "为克服单一手工特征的表达局限与高维拼接冗余，本文提出 MS-HL-FDR（Multi-Scale HOG + Spatial LBP + Fisher Discriminant Ratio Weighting + PCA + RBF-SVM）框架，包含三项递进设计："
    )
    add_bullet("1) 多尺度梯度-纹理互补融合（MS-HL）：",
               "联合提取精细尺度 HOG（cell=4×4，捕获笔画转折与领口袖口局部细节）、宏观尺度 HOG（cell=7×7，捕获整体轮廓结构）与 2×2 空间分块多半径 Uniform-LBP（R=1,P=8 与 R=2,P=16，捕获布料与表面局部纹理）。"
               "三组子特征在拼接前分别执行独立 L2 归一化，避免高维块主导距离度量。")
    add_bullet("2) 解析式 Fisher 判别比自适应加权（FDR Weighting）：",
               "完全不依赖深度网络梯度反向传播，仅在训练集上解析计算每一特征维度 d 的类间散度与类内散度之比：FDR_d = [Σ_c n_c (μ_{c,d} - μ_d)^2] / [Σ_c Σ_{x∈C_c} (x_d - μ_{c,d})^2 + ε]。"
               "构造平滑自适应权重 w_d = (FDR_d + 10^{-4})^γ（γ ∈ {0.25, 0.5} 由验证集选定，并按均值归一化），自动放大高区分度视觉维度、压制图像边缘背景噪声维度。")
    add_bullet("3) 判别加权 PCA 降维与 RBF 核非线性分类：",
               "在 FDR 加权后的特征空间执行主成分投影（压缩至 256 维），既去除了多尺度特征间的共线性冗余、将 RBF-SVM 推理速度成倍提升，又保留了高判别信息用于径向基核（RBF Kernel）的非线性边界划分。")

    # 4. Experiments and Results
    add_h1("4. Experiments and Results（实验与结果）")
    add_h2("4.1 公开数据集与严格可复现协议")
    add_p(
        "实验选用两个不同采集来源的权威公开基准数据集：MNIST 手写数字数据集（10 类，原始 28×28 灰度，[8]）与 UCI OptDigits 光学手写数字数据集（10 类，原始 8×8 经双三次插值统一至 28×28，[7]），均固化缓存并校验 SHA256。"
        "MNIST 采用分层采样 6,000 训练 / 1,000 验证 / 完整 10,000 官方测试；UCI OptDigits 采用分层采样 1,000 训练 / 250 验证 / 547 独立测试（固定随机种子 20261201，确保训练/验证/测试严格零交集）。"
        "所有超参数选择严格依据验证集准确率，评价指标包括测试集准确率（Accuracy）、宏平均 F1（Macro-F1）、有效特征维度及 CPU 单图端到端推理耗时（ms/img，含特征提取与分类）。"
    )

    add_h2("4.2 双数据集定量实验结果对比")
    add_table(
        ["模型名称", "MNIST Acc %", "MNIST F1 %", "OptDigits Acc %", "OptDigits F1 %", "有效维度", "MNIST 耗时 ms"],
        [
            [
                m_res[mid]["display_name"],
                f"{m_res[mid]['test_accuracy']*100:.2f}",
                f"{m_res[mid]['macro_f1']*100:.2f}",
                f"{f_res[mid]['test_accuracy']*100:.2f}",
                f"{f_res[mid]['macro_f1']*100:.2f}",
                str(m_res[mid]["effective_dim"]),
                f"{m_res[mid]['total_ms_per_img']:.3f}",
            ]
            for mid in MODEL_ORDER
        ],
        highlight_rows={7},
    )
    add_figure("dataset_comparison.png", "图 2：MNIST 与 UCI OptDigits 测试集上五类经典基线与本文改进方法的准确率对比", 6.3)

    add_h2("4.3 消融实验与误差模式分析")
    add_figure("ablation_analysis.png", "图 3：消融实验——多尺度 HOG+LBP 融合、RBF 核及解析式 FDR 加权+PCA 的逐项性能贡献", 6.0)
    add_figure("confusion_matrices.png", "图 4：本文 MS-HL-FDR 方法在 MNIST（左）与 UCI OptDigits（右）测试集上的行归一化混淆矩阵", 6.3)
    add_figure("accuracy_vs_latency.png", "图 5：MNIST 上各经典视觉内容模型的测试准确率与单图端到端推理耗时权衡", 5.8)

    m_ab1, m_ab2 = m_res["ablation_mshl_lsvm"], m_res["ablation_mshl_rbfsvm"]
    f_ab1, f_ab2 = f_res["ablation_mshl_lsvm"], f_res["ablation_mshl_rbfsvm"]
    add_p(
        f"消融结果清晰验证了每项改进的独立有效性：(1) 引入多尺度 HOG 与空间分块 Uniform-LBP 互补融合后（消融 1 vs 单尺度 HOG+LSVM），"
        f"MNIST 准确率由 {m_hog['test_accuracy']*100:.2f}% 提升至 {m_ab1['test_accuracy']*100:.2f}%（{(m_ab1['test_accuracy']-m_hog['test_accuracy'])*100:+.2f}%），"
        f"UCI OptDigits 由 {f_hog['test_accuracy']*100:.2f}% 提升至 {f_ab1['test_accuracy']*100:.2f}%（{(f_ab1['test_accuracy']-f_hog['test_accuracy'])*100:+.2f}%）；"
        f"(2) 引入 RBF 非线性核（消融 2）进一步将两数据集准确率推升至 {m_ab2['test_accuracy']*100:.2f}% 与 {f_ab2['test_accuracy']*100:.2f}%，但 1,732 高维特征导致推理耗时显著增加；"
        f"(3) 加入本文解析式 FDR 判别加权与 256 维 PCA 压缩后（MS-HL-FDR），不仅特征维度压缩超过 85%、单图分类推理大幅提速（MNIST 耗时由 {m_ab2['total_ms_per_img']:.3f} ms 降至 {m_prop['total_ms_per_img']:.3f} ms），"
        f"测试准确率更达到全场最高的 {m_prop['test_accuracy']*100:.2f}%（MNIST）与 {f_prop['test_accuracy']*100:.2f}%（UCI OptDigits）。"
    )

    # 5. Discussion
    add_h1("5. Discussion（讨论）")
    add_bullet("不同视觉内容算子的适配机理：",
               "从双数据集对比可见，在手写数字图像上，梯度形状特征 HOG 显著强于纯微纹理特征 LBP，说明字符类别判别主要由笔画边缘方向主导；"
               "而多尺度 HOG 与空间分块 Uniform-LBP 的互补融合再辅以解析式 FDR 加权，既保留了精细转折梯度又利用局部纹理抑制了笔画粗细波动，在两个不同采集分辨率的公开数据集上均表现出极强的泛化能力。")
    add_bullet("混淆矩阵揭示的细粒度难点：",
               "双数据集混淆矩阵显示，剩余极少数误分类主要集中于几何拓扑相近的数字对（如 4 与 9、3 与 8、5 与 8），尤其在 UCI OptDigits 低分辨率原始采集经插值放大后，部分闭合环路边缘趋于模糊，需要更高阶拓扑或曲率特征进一步区分。")
    add_bullet("方法局限与未来扩展：",
               "本实验在灰度手写光学图像数据集上开展；若面向高分辨率彩色自然图像（如 CIFAR-10、Caltech-101），可进一步在 MS-HL-FDR 框架中引入 HSV/Lab 颜色直方图、空间金字塔词袋（SPM-BoVW）或 VLAD 聚合编码，以拓展至更复杂的自然场景视觉分类。")

    # 6. Conclusion
    add_h1("6. Conclusion（结论）")
    add_p(
        "本文围绕完全不基于深度学习的经典计算机视觉图像分类任务，在 MNIST 与 UCI OptDigits 两个权威公开数据集上系统完成了五类经典视觉内容模型对比与三组递进消融实验。"
        "所提出的 MS-HL-FDR 框架通过多尺度 HOG 与空间分块 Uniform-LBP 互补表征、解析式 Fisher 判别比自适应加权以及 PCA 降维与 RBF-SVM 联合判别，"
        "在零神经网络参数条件下实现了双数据集全场最优分类精度与超过 85% 的特征维度压缩。全部源码、数据哈希清单、逐样本测试预测与自动核查脚本均已随 Git 提交记录完整交付，具备严格可复现性。"
    )

    # References
    add_h1("References（参考文献）")
    refs = [
        "[1] Dalal N, Triggs B. Histograms of Oriented Gradients for Human Detection. IEEE CVPR, 2005, 1: 886-893.",
        "[2] Ojala T, Pietikäinen M, Mäenpää T. Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns. IEEE TPAMI, 2002, 24(7): 971-987.",
        "[3] Daugman J G. Uncertainty Relation for Resolution in Space, Spatial Frequency, and Orientation Optimized by Two-Dimensional Visual Cortical Filters. JOSA A, 1985, 2(7): 1160-1169.",
        "[4] Cortes C, Vapnik V. Support-Vector Networks. Machine Learning, 1995, 20(3): 273-297.",
        "[5] Breiman L. Random Forests. Machine Learning, 2001, 45(1): 5-32.",
        "[6] Duda R O, Hart P E, Stork D G. Pattern Classification (2nd Edition). Wiley-Interscience, 2001.",
        "[7] Alpaydin E, Kaynak C. Optical Recognition of Handwritten Digits. UCI Machine Learning Repository, 1998. https://archive.ics.uci.edu/dataset/80/",
        "[8] LeCun Y, Bottou L, Bengio Y, Haffner P. Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE, 1998, 86(11): 2278-2324.",
    ]
    for r in refs:
        add_p(r)

    docx_path = ROOT / "课程大作业报告.docx"
    txt_path = ROOT / "课程大作业报告可编辑文本.txt"
    doc.save(str(docx_path))
    txt_path.write_text("\n".join(txt_lines), encoding="utf-8")
    print(f"Generated DOCX: {docx_path}")
    print(f"Generated TXT:  {txt_path}")


def main():
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    print("[1/2] Generating 5 SCI-style academic figures...")
    generate_figures(ROOT / "data", ROOT / "figures", summary)
    print("[2/2] Building SCI-format course report (DOCX + TXT)...")
    build_report(ROOT / "figures", summary)


if __name__ == "__main__":
    main()
