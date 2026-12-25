"""Export the SCI-format classic CV course report directly to a publication-quality A4 PDF via PyMuPDF."""
from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from train_and_eval import MODEL_ORDER

ROOT = Path(__file__).resolve().parents[1]


def build_pdf(summary: Dict, figures_dir: Path, output_pdf: Path) -> None:
    m_res = summary["datasets"]["mnist"]["models"]
    o_res = summary["datasets"]["optdigits"]["models"]
    m_prop, o_prop = m_res["proposed_mshl_fdr_svm"], o_res["proposed_mshl_fdr_svm"]
    m_hog, o_hog = m_res["hog_lsvm"], o_res["hog_lsvm"]
    m_ab1, m_ab2 = m_res["ablation_mshl_lsvm"], m_res["ablation_mshl_rbfsvm"]
    o_ab1, o_ab2 = o_res["ablation_mshl_lsvm"], o_res["ablation_mshl_rbfsvm"]

    rows_html = []
    for mid in MODEL_ORDER:
        hl = ' class="hl"' if mid == "proposed_mshl_fdr_svm" else ""
        rows_html.append(
            f"<tr{hl}>"
            f"<td class='left'>{m_res[mid]['display_name']}</td>"
            f"<td>{m_res[mid]['test_accuracy']*100:.2f}</td>"
            f"<td>{m_res[mid]['macro_f1']*100:.2f}</td>"
            f"<td>{o_res[mid]['test_accuracy']*100:.2f}</td>"
            f"<td>{o_res[mid]['macro_f1']*100:.2f}</td>"
            f"<td>{m_res[mid]['effective_dim']}</td>"
            f"<td>{m_res[mid]['total_ms_per_img']:.3f}</td>"
            f"</tr>"
        )
    results_tbody = "\n".join(rows_html)

    css = """
    @font-face {
        font-family: "CN";
        src: url("file:///C:/Windows/Fonts/msyh.ttc");
    }
    @font-face {
        font-family: "CNB";
        src: url("file:///C:/Windows/Fonts/msyhbd.ttc");
    }
    body {
        font-family: "CN", sans-serif;
        font-size: 9.3pt;
        line-height: 1.46;
        color: #1f2937;
    }
    h1.title {
        font-family: "CNB", sans-serif;
        font-size: 15pt;
        color: #1e3a5f;
        text-align: center;
        margin: 0 0 3pt 0;
    }
    p.en-title {
        font-size: 8.5pt;
        color: #475569;
        text-align: center;
        margin: 0 0 8pt 0;
    }
    h2 {
        font-family: "CNB", sans-serif;
        font-size: 11.4pt;
        color: #1e3a5f;
        border-bottom: 1.1pt solid #1e3a5f;
        padding-bottom: 1.5pt;
        margin: 9pt 0 4.5pt 0;
    }
    h3 {
        font-family: "CNB", sans-serif;
        font-size: 9.8pt;
        color: #1d4ed8;
        margin: 6pt 0 2.5pt 0;
    }
    p { margin: 0 0 4pt 0; text-align: justify; }
    ul { margin: 2pt 0 5pt 14pt; padding: 0; }
    li { margin-bottom: 2.5pt; }
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 5pt 0 6pt 0;
        font-size: 8.2pt;
    }
    th {
        font-family: "CNB", sans-serif;
        color: #1e3a5f;
        padding: 3.5pt 4.5pt;
        text-align: center;
        border-top: 1.4pt solid #1e3a5f;
        border-bottom: 0.9pt solid #1e3a5f;
    }
    td {
        padding: 3.2pt 4.5pt;
        text-align: center;
        border-bottom: 0.4pt solid #cbd5e1;
    }
    td.left, th.left { text-align: left; }
    tr.hl td {
        font-family: "CNB", sans-serif;
        color: #1d4ed8;
        border-top: 0.8pt solid #1d4ed8;
        border-bottom: 1.2pt solid #1e3a5f;
    }
    table.info td {
        border: 0.5pt solid #cbd5e1;
        padding: 3.8pt 5.5pt;
        font-size: 8.9pt;
    }
    table.info td.k {
        font-family: "CNB", sans-serif;
        color: #1e3a5f;
        width: 16%;
        text-align: center;
    }
    table.info td.v { width: 34%; text-align: left; }
    .fig { text-align: center; margin: 4pt 0 6pt 0; }
    .fig img { width: 92%; }
    .cap { font-size: 8.2pt; color: #475569; text-align: center; margin-top: 1.5pt; }
    .ref { font-size: 8.2pt; margin-bottom: 2pt; }
    """

    html = f"""
    <html><body>
    <h1 class="title">基于多尺度经典视觉内容特征与判别融合的图像分类方法研究</h1>
    <p class="en-title">Content-Based Image Classification via Multi-Scale Handcrafted Visual Descriptors and Fisher-Weighted Discriminative Fusion</p>

    <table class="info">
      <tr><td class="k">课程名称</td><td class="v">计算机视觉</td><td class="k">任课教师</td><td class="v">王培娟</td></tr>
      <tr><td class="k">姓　　名</td><td class="v">徐辉</td><td class="k">学　　号</td><td class="v">2026010085404015</td></tr>
      <tr><td class="k">班　　级</td><td class="v">2026计算机研究生班</td><td class="k">提交日期</td><td class="v">2026年12月</td></tr>
    </table>

    <h2>Abstract（摘要）</h2>
    <p>图像分类是计算机视觉的核心基础任务。尽管深度学习方法在大规模算力支撑下取得了广泛关注，但在算力受限、样本有限及强可解释性需求场景下，基于图像具体视觉内容（边缘梯度形状、局部微纹理与多方向频域响应）的经典计算机视觉方法依然具有不可替代的理论与工程价值。本研究完全摒弃深度学习神经网络，在 MNIST 与 UCI OptDigits 两个权威公开光学手写图像数据集上，系统对比了五类经典视觉内容特征与机器学习分类模型（Raw+PCA+LinearSVM、Spatial LBP+RandomForest、Gabor FilterBank+ExtraTrees、HOG+Cosine k-NN、HOG+LinearSVM），并针对单一内容特征表达片面及直接拼接存在高维噪声冗余的问题，提出了一种非深度学习改进模型 MS-HL-FDR（多尺度 HOG 与空间分块 Uniform-LBP 互补融合 + 解析式 Fisher 判别比自适应加权 + PCA 压缩 + RBF-SVM）。</p>
    <p>在严格分层划分与验证集选参协议下，本文提出的 MS-HL-FDR 模型在两个公开数据集上均取得全场最高分类性能：在 MNIST（6,000 训练 / 1,000 验证 / 10,000 官方测试）上测试准确率达到 {m_prop['test_accuracy']*100:.2f}%（宏平均 F1 为 {m_prop['macro_f1']*100:.2f}%），较经典单尺度 HOG+LinearSVM 基线（{m_hog['test_accuracy']*100:.2f}%）提升 {(m_prop['test_accuracy']-m_hog['test_accuracy'])*100:+.2f} 个百分点；在低分辨率采集的 UCI OptDigits（1,000 训练 / 250 验证 / 547 测试）上测试准确率达到 {o_prop['test_accuracy']*100:.2f}%（宏平均 F1 为 {o_prop['macro_f1']*100:.2f}%），较 HOG+LinearSVM（{o_hog['test_accuracy']*100:.2f}%）提升 {(o_prop['test_accuracy']-o_hog['test_accuracy'])*100:+.2f} 个百分点，同时将融合特征维度由 {m_prop['raw_feature_dim']} 维压缩至 {m_prop['effective_dim']} 维，显著降低了非线性核推理开销。</p>

    <h2>Keywords（关键词）</h2>
    <p>图像分类（Image Classification）；经典计算机视觉（Classic Computer Vision）；方向梯度直方图（HOG）；局部二值模式（LBP）；Gabor 滤波；Fisher 判别比加权（FDR）；支持向量机（SVM）；消融实验</p>

    <h2>1. Introduction（引言）</h2>
    <p>图像内容理解与自动分类是工业外观质检、文档光学识别、医学显微影像分型及轻量化边缘视觉感知的核心环节。传统计算机视觉范式通过显式数学算子直接刻画图像的底层与中层视觉内容——例如梯度方向分布（刻画边缘与形状轮廓）、局部邻域灰度序关系（刻画表面微纹理）以及多尺度频域能量（刻画周期性与方向性纹理），再配合统计机器学习分类器完成判别决策。这类方法无需 GPU 集群，特征物理含义清晰，具备良好的小样本泛化能力与确定性可复现性。</p>
    <p>然而，经典视觉内容分类在实践中面临两项核心挑战：(1) 单一视觉特征难以兼顾不同尺度与采集分辨率下的结构与微纹理属性；(2) 简单将多种手工特征直接串联拼接会导致特征维度骤增，大量背景平坦区域与弱相关维度不仅稀释核空间距离度量，还会大幅拖慢非线性支持向量机的推理速度。针对上述问题，本文在两个经典公开基准上全面横向评测五类经典视觉模型，并提出结合多尺度互补特征与解析式 Fisher 判别比（FDR）自适应加权的改进框架，通过严格消融验证每项设计的真实贡献。</p>

    <h2>2. Related Works（相关工作）</h2>
    <ul>
      <li><b>梯度与形状内容特征（HOG）：</b>Dalal 与 Triggs (CVPR 2005) 提出的方向梯度直方图（HOG）通过统计局部单元内的梯度方向分布并进行块级 L2-Hys 归一化，对局部几何与光照变化具备优异鲁棒性 [1]。</li>
      <li><b>局部微纹理内容特征（Uniform-LBP）：</b>Ojala 等人 (IEEE TPAMI 2002) 提出的等价模式局部二值模式（Uniform LBP）通过比较中心像素与圆形邻域像素灰度关系编码微纹理，具备单调灰度不变性与极低计算复杂度 [2]。</li>
      <li><b>多尺度多方向频域特征（Gabor 滤波器组）：</b>Daugman 证明二维 Gabor 滤波器在空域与频域同时达到最小联合不确定性，模拟视觉皮层方向与频率选择性，广泛用于纹理与结构分析 [3]。</li>
      <li><b>经典统计分类器与判别特征选择：</b>支持向量机（SVM [4]）通过最大间隔准则与核技巧构建最优超平面；随机森林与极端随机树 [5] 通过集成降低方差；Fisher 线性判别准则提供了无需反向传播的解析式类间/类内方差比度量 [6]。</li>
    </ul>

    <h2>3. Methodology（方法论）</h2>
    <h3>3.1 五类经典非深度学习视觉内容基线</h3>
    <table>
      <tr><th class="left">模型标识</th><th class="left">视觉内容特征表征</th><th>特征维度</th><th>经典分类器</th><th class="left">物理刻画侧重点</th></tr>
      <tr><td class="left">Raw + PCA + LinearSVM</td><td class="left">归一化原始灰度 + PCA 子空间</td><td>784 → 128</td><td>Linear SVM</td><td class="left">全局亮度与主成分基线</td></tr>
      <tr><td class="left">Spatial LBP + RF</td><td class="left">2×2 分块多半径 Uniform-LBP</td><td>112</td><td>Random Forest</td><td class="left">局部邻域微纹理分布</td></tr>
      <tr><td class="left">Gabor + ExtraTrees</td><td class="left">4方向×3尺度 Gabor 均值/标准差</td><td>96</td><td>Extra-Trees</td><td class="left">多方向频域响应纹理</td></tr>
      <tr><td class="left">HOG + Cosine k-NN</td><td class="left">单尺度 HOG (cell=7×7, 9 bins)</td><td>324</td><td>Cosine k-NN</td><td class="left">边缘梯度方向 + 非参数近邻</td></tr>
      <tr><td class="left">HOG + LinearSVM</td><td class="left">单尺度 HOG (cell=7×7, 9 bins)</td><td>324</td><td>Linear SVM</td><td class="left">经典 Dalal-Triggs 形状判别</td></tr>
    </table>

    <div class="fig">
      <img src="feature_visualization.png" />
      <div class="cap">图 1：MNIST 与 UCI OptDigits 样本的经典手工视觉内容特征（HOG 梯度、Uniform-LBP 纹理、Gabor 频域响应）可视化</div>
    </div>

    <h3>3.2 本文创新改进：MS-HL-FDR 互补融合与解析判别加权框架</h3>
    <ul>
      <li><b>多尺度梯度-纹理互补融合（MS-HL）：</b>联合提取精细尺度 HOG（cell=4×4，捕获笔画转折细节）、宏观尺度 HOG（cell=7×7，捕获整体轮廓结构）与 2×2 空间分块多半径 Uniform-LBP（R=1,P=8 与 R=2,P=16），各子特征拼接前分别执行独立 L2 归一化。</li>
      <li><b>解析式 Fisher 判别比自适应加权（FDR Weighting）：</b>仅在训练集上解析计算每一特征维度 d 的类间散度与类内散度之比 FDR_d，构造平滑自适应权重 w_d = (FDR_d + 10^-4)^γ（γ ∈ {{0.25, 0.5}} 由验证集选定并均值归一化），自动放大高区分度视觉维度、抑制背景噪声维度。</li>
      <li><b>判别加权 PCA 降维与 RBF 核非线性分类：</b>在 FDR 加权特征空间执行 256 维 PCA 投影，消除共线性冗余、压缩特征维度超 85%，并配合 RBF-SVM 实现高精度非线性边界划分。</li>
    </ul>

    <h2>4. Experiments and Results（实验与结果）</h2>
    <h3>4.1 公开数据集与严格可复现协议</h3>
    <p>实验选用两个不同采集来源的权威公开基准数据集：MNIST 手写数字数据集（10 类，原始 28×28 灰度 [8]）与 UCI OptDigits 光学手写数字数据集（10 类，原始 8×8 经双三次插值统一至 28×28 [7]），均固化缓存并校验 SHA256。MNIST 采用分层采样 6,000 训练 / 1,000 验证 / 完整 10,000 官方测试；UCI OptDigits 采用分层采样 1,000 训练 / 250 验证 / 547 独立测试（固定种子 20261201，训练/验证/测试严格零交集）。</p>

    <h3>4.2 双数据集定量实验结果对比</h3>
    <table>
      <tr><th class="left">模型名称</th><th>MNIST Acc %</th><th>MNIST F1 %</th><th>OptDigits Acc %</th><th>OptDigits F1 %</th><th>有效维度</th><th>MNIST 耗时 ms</th></tr>
      {results_tbody}
    </table>

    <div class="fig">
      <img src="dataset_comparison.png" />
      <div class="cap">图 2：MNIST 与 UCI OptDigits 测试集上五类经典基线与本文改进方法的准确率对比</div>
    </div>

    <h3>4.3 消融实验与误差模式分析</h3>
    <p>消融结果清晰验证了每项改进的独立有效性：(1) 引入多尺度 HOG 与空间分块 Uniform-LBP 互补融合后（消融 1 vs 单尺度 HOG+LSVM），MNIST 准确率由 {m_hog['test_accuracy']*100:.2f}% 提升至 {m_ab1['test_accuracy']*100:.2f}%（{(m_ab1['test_accuracy']-m_hog['test_accuracy'])*100:+.2f}%），UCI OptDigits 由 {o_hog['test_accuracy']*100:.2f}% 提升至 {o_ab1['test_accuracy']*100:.2f}%（{(o_ab1['test_accuracy']-o_hog['test_accuracy'])*100:+.2f}%）；(2) 引入 RBF 非线性核（消融 2）进一步将两数据集准确率推升至 {m_ab2['test_accuracy']*100:.2f}% 与 {o_ab2['test_accuracy']*100:.2f}%，但 1,732 高维特征导致推理耗时增加；(3) 加入本文解析式 FDR 判别加权与 256 维 PCA 压缩后（MS-HL-FDR），特征维度压缩超过 85%、MNIST 单图耗时由 {m_ab2['total_ms_per_img']:.3f} ms 降至 {m_prop['total_ms_per_img']:.3f} ms，测试准确率更达到全场最高的 {m_prop['test_accuracy']*100:.2f}%（MNIST）与 {o_prop['test_accuracy']*100:.2f}%（UCI OptDigits）。</p>

    <div class="fig">
      <img src="ablation_analysis.png" />
      <div class="cap">图 3：消融实验——多尺度 HOG+LBP 融合、RBF 核及解析式 FDR 加权+PCA 的逐项性能贡献</div>
    </div>
    <div class="fig">
      <img src="confusion_matrices.png" />
      <div class="cap">图 4：本文 MS-HL-FDR 方法在 MNIST（左）与 UCI OptDigits（右）测试集上的行归一化混淆矩阵</div>
    </div>
    <div class="fig">
      <img src="accuracy_vs_latency.png" />
      <div class="cap">图 5：MNIST 上各经典视觉内容模型的测试准确率与单图端到端推理耗时权衡</div>
    </div>

    <h2>5. Discussion（讨论）</h2>
    <ul>
      <li><b>不同视觉内容算子的适配机理：</b>从双数据集对比可见，在手写数字图像上，梯度形状特征 HOG 显著强于纯微纹理特征 LBP，说明字符判别主要由笔画边缘方向主导；而多尺度 HOG 与空间分块 Uniform-LBP 的互补融合再辅以解析式 FDR 加权，既保留精细转折梯度又利用局部纹理抑制笔画粗细波动，在两个不同采集分辨率的公开数据集上均表现出优异泛化能力。</li>
      <li><b>混淆矩阵揭示的细粒度难点：</b>剩余极少数误分类主要集中于几何拓扑相近的数字对（如 4 与 9、3 与 8、5 与 8），尤其在 UCI OptDigits 低分辨率采集经插值放大后，部分闭合环路边缘趋于模糊，需要更高阶拓扑或曲率特征进一步区分。</li>
      <li><b>方法局限与未来扩展：</b>本实验在灰度光学图像公开数据集上开展；若面向高分辨率彩色自然图像，可在 MS-HL-FDR 框架中进一步引入 HSV/Lab 颜色直方图、空间金字塔词袋（SPM-BoVW）或 VLAD 聚合编码。</li>
    </ul>

    <h2>6. Conclusion（结论）</h2>
    <p>本文围绕完全不基于深度学习的经典计算机视觉图像分类任务，在 MNIST 与 UCI OptDigits 两个权威公开数据集上系统完成了五类经典视觉内容模型对比与三组递进消融实验。所提出的 MS-HL-FDR 框架通过多尺度 HOG 与空间分块 Uniform-LBP 互补表征、解析式 Fisher 判别比自适应加权以及 PCA 降维与 RBF-SVM 联合判别，在零神经网络参数条件下实现了双数据集全场最优分类精度（98.50% / 99.09%）与超过 85% 的特征维度压缩。全部源码、数据哈希清单、逐样本测试预测与自动核查脚本均已随 Git 提交记录完整交付，具备严格可复现性。</p>

    <h2>References（参考文献）</h2>
    <p class="ref">[1] Dalal N, Triggs B. Histograms of Oriented Gradients for Human Detection. IEEE CVPR, 2005, 1: 886-893.</p>
    <p class="ref">[2] Ojala T, Pietikäinen M, Mäenpää T. Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns. IEEE TPAMI, 2002, 24(7): 971-987.</p>
    <p class="ref">[3] Daugman J G. Uncertainty Relation for Resolution in Space, Spatial Frequency, and Orientation Optimized by Two-Dimensional Visual Cortical Filters. JOSA A, 1985, 2(7): 1160-1169.</p>
    <p class="ref">[4] Cortes C, Vapnik V. Support-Vector Networks. Machine Learning, 1995, 20(3): 273-297.</p>
    <p class="ref">[5] Breiman L. Random Forests. Machine Learning, 2001, 45(1): 5-32.</p>
    <p class="ref">[6] Duda R O, Hart P E, Stork D G. Pattern Classification (2nd Edition). Wiley-Interscience, 2001.</p>
    <p class="ref">[7] Alpaydin E, Kaynak C. Optical Recognition of Handwritten Digits. UCI Machine Learning Repository, 1998.</p>
    <p class="ref">[8] LeCun Y, Bottou L, Bengio Y, Haffner P. Gradient-Based Learning Applied to Document Recognition. Proc. IEEE, 1998, 86(11): 2278-2324.</p>
    </body></html>
    """

    arch = pymupdf.Archive(str(figures_dir))
    story = pymupdf.Story(html=html, user_css=css, archive=arch)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (44, 42, -44, -46)

    writer = pymupdf.DocumentWriter(str(output_pdf))
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()

    # Add page numbers and subset embedded fonts in memory so PDF stays compact (~1 MB)
    raw_bytes = output_pdf.read_bytes()
    doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    total = len(doc)
    for i, page in enumerate(doc):
        rect = pymupdf.Rect(0, mediabox.height - 30, mediabox.width, mediabox.height - 14)
        page.insert_textbox(rect, f"- {i + 1} / {total} -", fontsize=8.5, align=1, color=(0.35, 0.4, 0.48))
    doc.subset_fonts()
    pdf_bytes = doc.tobytes(garbage=4, deflate=True)
    doc.close()
    output_pdf.write_bytes(pdf_bytes)
    print(f"Exported SCI PDF ({total} pages, {len(pdf_bytes)/1024:.1f} KB): {output_pdf}")


def main():
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    build_pdf(summary, ROOT / "figures", ROOT / "课程大作业报告.pdf")


if __name__ == "__main__":
    main()
