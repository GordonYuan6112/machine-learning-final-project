# -*- coding: utf-8 -*-
"""根据 results/metrics.json 与 figures/ 生成实验报告 Word 文档 (实验报告.docx)。"""
import os
import json
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.opc.constants import RELATIONSHIP_TYPE as RT

FONT = "Microsoft YaHei"
RES = os.path.join("results", "metrics.json")
FIG = "figures"

m = json.load(open(RES, encoding="utf-8"))

doc = Document()

# 默认正文字体
style = doc.styles["Normal"]
style.font.name = FONT
style.font.size = Pt(11)
style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)


def add_para(text, size=11, bold=False, align=None, color=None, space_after=6):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = FONT
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    if color:
        run.font.color.rgb = RGBColor(*color)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    return p


def add_heading(text, level=1):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = FONT
    run.bold = True
    run.font.size = Pt({1: 16, 2: 13, 3: 12}[level])
    run.font.color.rgb = RGBColor(0x1F, 0x3B, 0x63)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    return p


def add_picture(path, caption=None, width=6.0):
    if os.path.exists(path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(path, width=Inches(width))
        if caption:
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = cap.add_run(caption)
            r.font.name = FONT
            r.font.size = Pt(9)
            r.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
            r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)


def add_table(headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        r = hdr[i].paragraphs[0].add_run(h)
        r.bold = True
        r.font.name = FONT
        r.font.size = Pt(10)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    for row in rows:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.name = FONT
            r.font.size = Pt(10)
            r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    return table


def add_hyperlink(paragraph, url, text, color="0563C1"):
    """在段落中插入一个可点击的超链接。"""
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    c = OxmlElement("w:color")
    c.set(qn("w:val"), color)
    rPr.append(c)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)
    return hyperlink


def add_cls_report_table(report, class_names):
    """渲染 classification_report(output_dict=True) 为逐类别表格。"""
    rows = []
    for cn in class_names:
        if cn in report and isinstance(report[cn], dict):
            r = report[cn]
            rows.append([cn, round(r["precision"], 3), round(r["recall"], 3),
                         round(r["f1-score"], 3), int(r["support"])])
    for avg in ("macro avg", "weighted avg"):
        if avg in report:
            r = report[avg]
            rows.append([avg, round(r["precision"], 3), round(r["recall"], 3),
                         round(r["f1-score"], 3), int(r["support"])])
    add_table(["类别", "精确率", "召回率", "F1", "支持数"], rows)


def get(name, key):
    return m.get(name, {}).get(key)


_bm_path = os.path.join("results", "bbc_metrics.json")
bm = json.load(open(_bm_path, encoding="utf-8")) if os.path.exists(_bm_path) else {}


def getb(name, key):
    return bm.get(name, {}).get(key)


# ============================ 封面标题 ============================
add_para("《机器学习》大作业实验报告", size=22, bold=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, color=(0x1F, 0x3B, 0x63), space_after=4)
add_para("基于多类机器学习的 ECG5000 分类与深度学习的 BBC 文本分类实践", size=14,
         align=WD_ALIGN_PARAGRAPH.CENTER, color=(0x44, 0x44, 0x44), space_after=2)
add_para("姓名：__________    学号：__________    班级：__________", size=11,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_after=14)

# ============================ 摘要 ============================
GITHUB_URL = "https://github.com/GordonYuan6112/machine-learning-final-project"
add_heading("摘要", 1)
add_para(
    "本实验围绕机器学习与深度学习的分类任务展开，分别选取 ECG5000 心电图数据集（基础题）与 "
    "BBC 新闻文本数据集（附加题）开展实践。基础题应用逻辑回归、K 近邻、支持向量机、随机森林、"
    "多层感知机共 5 类有监督方法，以及 K-Means 1 类无监督方法进行对比，计算准确率、精确率、召回率、"
    "F1 等指标并可视化训练过程与混淆矩阵；进而按训练集 5 折交叉验证选定随机森林作为最优方法，从超参数"
    "调优、特征工程与特征选择、PCA 降维三个角度进行优化。附加题构建 LSTM（RNN）文本分类器，比较基线"
    "单层单向 LSTM 与优化双向 LSTM + Dropout 正则化的性能。结果表明，多种机器学习方法均能有效完成"
    f"心电信号分类（测试集准确率最高达 {get('支持向量机 SVM', 'accuracy')}），PCA 降维在基本保持精度的"
    "同时显著压缩了特征维度；双向 LSTM 将 BBC 文本分类测试集准确率由 "
    f"{getb('LSTM(基线)', 'accuracy')} 提升至 {getb('LSTM(优化)', 'accuracy')}。")
p = add_para("本实验的完整代码、数据、结果与可视化图均已开源，GitHub 下载链接：", space_after=2)
add_hyperlink(p, GITHUB_URL, GITHUB_URL)

# ============================ 一、数据集背景 ============================
add_heading("一、数据集背景", 1)
add_para(
    "ECG5000 是时间序列分类领域最常用的基准数据集之一，来源于 UCR/UEA 时间序列分类档案库，"
    "原始数据取自 PhysioNet 的 BIDMC 充血性心力衰竭数据库（chfdb 记录 chf07），类别标签由"
    "自动标注产生。该数据集对单导联心电图（ECG）按心跳进行了切分，共包含 5000 条长度为 140 个"
    "时间步的心电信号（官方档案中的原始划分为训练集 500 条、测试集 4500 条）。"
    "每条样本对应一次完整心跳，并被标注为以下 5 个类别：")
add_para("（1）正常搏动（Normal）；（2）R-on-T 室性早搏（R-on-T PVC）；"
         "（3）室性早搏（PVC）；（4）室上性早搏（SP）；"
         "（5）未分类搏动（UB）。", space_after=6)
add_para(
    "本实验的任务是基于这 140 个时间步的信号特征，构建机器学习分类模型，自动识别每一段心电信号"
    "所对应的心跳类型，从而实现对不同类型心跳信号的自动分类，为心电信号识别与心律失常辅助分析"
    "算法研究提供实验依据。")
add_picture(os.path.join(FIG, "01_类别分布.png"), "图1  训练集各类别样本数量分布", 5.5)
add_picture(os.path.join(FIG, "02_示例波形.png"), "图2  五类心跳信号的示例波形", 6.5)

# ============================ 二、方法概述 ============================
add_heading("二、实验方法概述", 1)
add_heading("2.1 有监督学习方法（基础题，共 5 类）", 2)
add_para(
    "（1）逻辑回归（Logistic Regression）：线性分类模型，通过 Softmax 对多类别进行建模；"
    "（2）K 近邻（KNN）：基于样本在特征空间中的距离进行投票分类，直观且无需训练；"
    "（3）支持向量机（SVM）：采用 RBF 核函数，在高维空间寻找最大间隔分类超平面，适合小样本高维数据；"
    "（4）随机森林（Random Forest）：集成学习方法，通过多棵决策树投票，抗过拟合能力强；"
    "（5）多层感知机（MLP）：前馈神经网络（隐层结构 100→50，最大迭代 300 次），通过反向传播迭代训练，"
    "可拟合非线性决策边界。")
add_heading("2.2 无监督学习方法（基础题，1 类）", 2)
add_para(
    "K-Means 聚类：在标准化后的特征空间中将样本划分为 5 个簇。聚类标签与真实类别的对应关系"
    "仅利用训练集标签通过匈牙利算法确定，并将该固定映射应用于测试集评价，避免测试集标签参与映射过程；"
    "以调整兰德指数（ARI）、归一化互信息（NMI）和映射后准确率进行评价。")
add_heading("2.3 深度学习方法（附加题，1 类）", 2)
add_para(
    "长短时记忆网络（LSTM）：一种循环神经网络（RNN），通过门控机制建模序列数据的长程依赖关系。"
    "附加题采用 BBC 新闻文本数据集，将文本按词切分并映射为词向量序列后送入 LSTM 进行分类。"
    "实验比较了基线 LSTM 与优化 LSTM（双向 + Dropout 正则化）的性能。")

# ============================ 三、实验环境与数据划分 ============================
add_heading("三、实验环境与数据划分", 1)
add_para(
    "实验环境：Python 3.11，主要使用 numpy、pandas、scikit-learn、matplotlib、seaborn 以及 "
    "PyTorch（CPU）等库。为保证可复现性，随机种子固定为 42。")
add_para(
    f"数据划分：将 UCR 档案中的 {m.get('n_total')} 条样本合并后，按 90%/10% 分层随机划分"
    f"（随机种子 42），得到训练集 {m.get('n_train')} 条、测试集 {m.get('n_test')} 条，"
    f"每条样本 {m.get('n_timesteps')} 维时间步特征（原始数据已按 UCR 规范逐样本 z-标准化）。"
    "模型在训练集上拟合；选定模型的选择与超参数搜索均基于训练集上的 5 折交叉验证，测试集仅用于最终的"
    "独立评价与各方法结果的统一展示，避免测试集参与模型选择。所有预处理（K-Means 的标准化、特征选择、"
    "PCA）均仅在训练集上拟合后应用到测试集，避免数据泄漏。深度学习部分在训练集内部再按 85%/15% 分层"
    "划分为训练/验证集，用于监控训练过程与选模。")

# ============================ 四、有监督方法结果 ============================
add_heading("四、有监督方法实验结果", 1)
add_para("各方法在测试集上的评价指标与训练集 5 折交叉验证准确率如下表所示：")
sup_names = ["逻辑回归 LogisticRegression", "K近邻 KNN", "支持向量机 SVM",
             "随机森林 RandomForest", "多层感知机 MLP"]
sup_rows = []
for n in sup_names:
    sup_rows.append([n.split(" ")[0], get(n, "accuracy"), m.get(n + " (CV)"),
                     get(n, "precision"), get(n, "recall"), get(n, "f1")])
add_table(["方法", "测试集准确率", "5折CV准确率", "精确率(macro)", "召回率(macro)", "F1(macro)"], sup_rows)
add_para("")
add_picture(os.path.join(FIG, "05_指标对比.png"), "图3  各分类方法评估指标对比", 6.3)
add_picture(os.path.join(FIG, "06_学习曲线.png"), "图4  各方法学习曲线（训练/交叉验证准确率）", 6.5)
add_picture(os.path.join(FIG, "07_MLP损失曲线.png"), "图5  多层感知机(MLP)训练损失变化曲线", 5.0)
add_picture(os.path.join(FIG, "08_混淆矩阵.png"), "图6  各方法混淆矩阵（按行归一化）", 6.5)
add_para(
    "综合比较五种模型在测试集上的评价指标与训练集 5 折交叉验证准确率可见：SVM 与 MLP 在测试集上取得"
    f"最高准确率（均为 {get('支持向量机 SVM', 'accuracy')}），而随机森林在训练集 5 折交叉验证上取得最高"
    f"平均准确率（{m.get('随机森林 RandomForest (CV)')}）。这说明随机森林在训练集上的泛化估计更为稳定，"
    f"MLP 虽测试集准确率较高，但其交叉验证准确率（{m.get('多层感知机 MLP (CV)')}）明显偏低，存在一定"
    "过拟合。本实验以训练集 5 折交叉验证准确率作为模型选择的主要依据，选取随机森林作为后续优化实验的"
    "研究对象。需要指出的是，模型选择标准的不同会导致所选模型不同，这里以交叉验证结果为准，以避免测试集"
    "参与模型选择。")

# ============================ 五、无监督方法对比 ============================
add_heading("五、无监督方法对比（K-Means）", 1)
add_para("K-Means 聚类在标准化特征上的评价结果如下：")
km = m.get("KMeans聚类", {})
add_table(["方法", "映射后准确率", "调整兰德指数(ARI)", "归一化互信息(NMI)"],
          [["K-Means", km.get("accuracy"), km.get("ARI"), km.get("NMI")]])
add_para("")
add_picture(os.path.join(FIG, "04_KMeans聚类对比.png"),
            "图7  K-Means 聚类与真实标签对比（PCA 二维投影）", 6.0)
add_para(
    "无监督聚类的映射后准确率明显低于有监督方法，这说明心电信号类别在原始特征空间中存在重叠，"
    "仅靠无监督划分难以完全区分，体现了有监督学习利用标签信息的必要性。")

# ============================ 六、选定模型的优化实验 ============================
add_heading("六、选定模型的优化实验", 1)
sel_feats = m.get("selected_features", [])
sel_str = "、".join(sel_feats) if sel_feats else "见代码"
add_para(
    f"以{m.get('best_method').split(' ')[0]}为基线，从三个角度进行优化："
    "（1）超参数调优：使用 GridSearchCV 进行 5 折交叉验证网格搜索；"
    "（2）特征工程 + 特征选择：首先从原始 140 维心电序列中提取均值、标准差、分位数、能量、过零率、"
    "峰值位置等 11 个统计特征，再利用随机森林计算特征重要性，筛选出其中 6 个重要特征，"
    f"最终使用这 6 维特征训练分类器（保留的特征为：{sel_str}）；"
    "（3）PCA 降维：保留 95% 方差的主成分。"
    "特征选择与 PCA 均仅在训练集上拟合后应用到测试集，避免数据泄漏。优化前后对比如下：")
best_name = m.get("best_method")
opt_rows = [
    [f"原始{best_name.split(' ')[0]}（基线）", get(best_name, "accuracy"), get(best_name, "precision"),
     get(best_name, "recall"), get(best_name, "f1")],
    ["超参数调优", get("超参数调优后", "accuracy"), get("超参数调优后", "precision"),
     get("超参数调优后", "recall"), get("超参数调优后", "f1")],
    ["特征工程+选择", get("特征工程+选择", "accuracy"), get("特征工程+选择", "precision"),
     get("特征工程+选择", "recall"), get("特征工程+选择", "f1")],
    ["PCA降维", get("PCA降维", "accuracy"), get("PCA降维", "precision"),
     get("PCA降维", "recall"), get("PCA降维", "f1")],
]
add_table(["方法", "准确率", "精确率(macro)", "召回率(macro)", "F1(macro)"], opt_rows)
add_para("")
add_picture(os.path.join(FIG, "09_优化前后对比.png"), "图8  选定模型优化前后测试集准确率对比", 5.5)
add_picture(os.path.join(FIG, "10_优化后混淆矩阵.png"), f"图9  超参数调优后 {best_name.split(' ')[0]} 混淆矩阵（按行归一化）", 5.2)
add_para(f"超参数调优后 {best_name.split(' ')[0]} 的逐类别分类报告如下表：")
add_cls_report_table(m.get("classification_report", {}),
                     ["正常(Normal)", "R-on-T室性早搏", "室性早搏(PVC)", "室上性早搏(SP)", "未分类搏动(UB)"])
add_para(
    f"实验结果表明，三种优化策略在测试集上的分类指标均未超过原始{best_name.split(' ')[0]}模型"
    f"（准确率 {get(best_name, 'accuracy')}），但在特征维度压缩和模型复杂度控制方面体现出不同价值。"
    "其中，PCA 将特征维度由 140 维降低至 18 维，测试集准确率与原始模型基本持平"
    f"（{get('PCA降维', 'accuracy')}），实现了较明显的降维；"
    "特征工程与特征选择将原始序列压缩至 6 维统计特征，但分类性能下降相对明显"
    f"（准确率 {get('特征工程+选择', 'accuracy')}）；超参数调优后的测试集指标也略低于原始模型"
    f"（准确率 {get('超参数调优后', 'accuracy')}）。因此，原始{best_name.split(' ')[0]}仍是这些优化"
    "方案中测试集分类性能最好的模型，降维与特征选择则体现了精度和复杂度之间的权衡。")
add_para(
    "需要说明的是，ECG5000 数据集存在明显的类别不平衡，测试集中未分类搏动（UB）仅 2 条样本，"
    "导致少数类的宏平均召回率、宏平均 F1 等指标对个别样本的判别结果较为敏感、存在一定波动。"
    "后续可采用重复分层交叉验证等方式进一步检验模型的稳定性。")

# ============================ 七、附加题：深度学习 ============================
add_heading("七、附加题：深度学习 LSTM 文本分类（BBC）", 1)
if bm:
    add_para(
        f"附加题采用 BBC 新闻文本数据集（{bm.get('n_docs')} 篇文档，5 个类别：商业、娱乐、政治、体育、"
        f"科技）。首先按 80%/20% 分层随机划分训练/测试集（随机种子 42，训练 {bm.get('n_train')} 篇、测试 "
        f"{bm.get('n_test')} 篇），再将训练数据按 85%/15% 划分为训练集 {bm.get('n_train_fit')} 篇与验证集 "
        f"{bm.get('n_val')} 篇。随后仅使用 {bm.get('n_train_fit')} 篇真实训练文本统计词频并构建词表"
        "（取频次最高的 8000 词，另含 <PAD>/<UNK> 特殊符），验证集与测试集均用该词表编码、未登录词统一"
        f"映射为 <UNK>，以避免预处理信息泄漏。每条文档映射为定长（{bm.get('max_len')}）词索引序列：不足则"
        f"尾部补 <PAD>、超出则截断保留前 {bm.get('max_len')} 个词（新闻主题信息多集中在开头导语部分，"
        f"全集中约 {round((bm.get('truncation_ratio') or 0) * 100)}% 的文档被截断）。构建 LSTM 循环神经网络："
        "词嵌入（128 维）→ LSTM（隐层 128 维、单层，采用 pack_padded_sequence 按实际长度处理变长序列，"
        "避免尾部 <PAD> 干扰双向 LSTM）→ 时间维最大池化 → 全连接分类层。"
        "基线模型为单层单向 LSTM，优化模型采用双向 LSTM + Dropout(0.5) 正则化。使用 Adam 优化器"
        "（学习率 1e-3）、交叉熵损失训练 25 个 epoch，batch size 64，验证集用于监控训练过程与选模，"
        "测试集仅用于最终评价。两种模型测试集指标如下：")
    add_table(["方法", "准确率", "精确率(macro)", "召回率(macro)", "F1(macro)"],
              [["LSTM(基线)", getb("LSTM(基线)", "accuracy"), getb("LSTM(基线)", "precision"),
                getb("LSTM(基线)", "recall"), getb("LSTM(基线)", "f1")],
               ["LSTM(优化)", getb("LSTM(优化)", "accuracy"), getb("LSTM(优化)", "precision"),
                getb("LSTM(优化)", "recall"), getb("LSTM(优化)", "f1")]])
    add_para("")
    add_picture(os.path.join("figures_bbc", "01_类别分布.png"), "图10  BBC 数据集各类别文档数量分布", 5.5)
    add_picture(os.path.join("figures_bbc", "02_文档长度分布.png"), "图11  BBC 文档词数分布", 5.0)
    add_picture(os.path.join("figures_bbc", "03_LSTM损失曲线.png"), "图12  LSTM 训练/验证损失曲线", 6.3)
    add_picture(os.path.join("figures_bbc", "04_LSTM准确率曲线.png"), "图13  LSTM 训练/验证准确率曲线", 6.3)
    add_picture(os.path.join("figures_bbc", "05_LSTM混淆矩阵.png"), "图14  优化 LSTM 混淆矩阵", 5.2)
    add_picture(os.path.join("figures_bbc", "06_优化前后对比.png"), "图15  LSTM 优化前后测试集准确率对比", 5.0)
    add_para("优化 LSTM 的逐类别分类报告如下表：")
    add_cls_report_table(bm.get("classification_report", {}),
                         ["business", "entertainment", "politics", "sport", "tech"])

    base_acc = getb("LSTM(基线)", "accuracy")
    opt_acc = getb("LSTM(优化)", "accuracy")
    base_f1 = getb("LSTM(基线)", "f1")
    opt_f1 = getb("LSTM(优化)", "f1")
    if opt_acc >= base_acc - 0.001:
        verdict = ("优化模型通过双向结构同时利用文本的前后文信息，并借助 Dropout 抑制小样本训练下的"
                   "过拟合，取得了更好或相当的分类效果。")
    else:
        verdict = ("在本数据集上，双向结构加 Dropout 的优化模型与基线性能相当，未带来稳定提升，"
                   "说明更复杂的结构并不必然优于简单结构，深度模型的改进仍需更系统的调参与消融实验。")
    add_para(
        f"基线 LSTM 与优化 LSTM（双向 + Dropout 正则化）在测试集上分别取得 {base_acc} 与 {opt_acc} 的"
        f"准确率，宏平均 F1 分别为 {base_f1} 与 {opt_f1}。" + verdict)
else:
    add_para("（未运行：缺少 BBC 数据或 PyTorch 环境。）")

# ============================ 八、总结 ============================
add_heading("八、总结", 1)
add_para(
    "本实验以 ECG5000 心电图数据集为对象，完整实现了“数据处理 → 模型构建 → 评估对比 → "
    "可视化 → 优化”的机器学习分类流程。实验中应用了逻辑回归、K 近邻、支持向量机、随机森林、"
    "多层感知机共 5 类有监督方法，以及 K-Means 1 类无监督方法进行对比，计算了准确率、精确率、"
    "召回率、F1 等指标，并可视化训练过程与混淆矩阵。在此基础上，对按交叉验证选定的"
    f"{m.get('best_method').split(' ')[0]}模型进行了超参数调优、特征工程与降维等优化；附加题则以 BBC "
    "新闻文本数据集为对象，构建了 LSTM 深度学习文本分类器，并比较了基线 LSTM 与双向 + Dropout 优化"
    " LSTM 的性能。"
    "结果表明，多类机器学习方法均能较好地完成心电信号分类：PCA 降维在基本保持分类准确率的情况下"
    "显著减少了特征维度，而特征工程与特征选择通过压缩特征数量提高了模型的简洁性，但也带来了较明显的"
    "分类性能下降。BBC 文本分类实验表明，双向 LSTM 结合 Dropout 正则化能够进一步改善文本分类效果。")
add_para(
    "需要说明的是，ECG5000 的 5000 次心跳均来自同一段患者心电记录，因此实验结果主要反映模型在该"
    "数据集内部的分类表现，尚不能代表模型对不同患者心电信号的泛化能力。")

# ============================ 九、参考文献 ============================
add_heading("九、参考文献", 1)
add_para(
    "[1] UCR/UEA Time Series Classification Archive: ECG5000 数据集. "
    "https://www.timeseriesclassification.com/description.php?Dataset=ECG5000")
add_para(
    "[2] Greene D., Cunningham P. Practical Solutions to the Problem of Diagonal Dominance in "
    "Kernel Document Clustering. ICML, 2006.")
add_para(
    "[3] BBC Datasets. http://mlg.ucd.ie/datasets/bbc.html")

doc.save("实验报告.docx")
print("已生成实验报告: 实验报告.docx")
