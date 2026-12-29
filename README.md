# 机器学习大作业：多类机器学习与深度学习分类实践

- **基础题（80 分）**：ECG5000 心电图数据集分类 —— 5 类有监督方法 + 1 类无监督方法。
- **附加题（20 分）**：BBC 新闻文本分类 —— 深度学习 LSTM（RNN）。

## 目录结构

```
大作业/
├── data/
│   ├── ECG5000_TRAIN.txt        # ECG5000 原始文件（500 条）
│   ├── ECG5000_TEST.txt         # ECG5000 原始文件（4500 条）
│   └── bbc/                     # BBC 新闻数据（2225 篇，5 类）
├── ecg5000_classification.py    # 基础题主程序
├── ecg5000_classification.ipynb # 基础题 Notebook
├── bbc_classification.py        # 附加题主程序（LSTM 文本分类）
├── bbc_classification.ipynb     # 附加题 Notebook
├── make_notebook.py             # 由 .py 生成 ECG5000 notebook
├── make_report.py               # 生成实验报告 .docx
├── figures/                     # 基础题可视化图（PNG）
├── figures_bbc/                 # 附加题可视化图（PNG）
├── results/
│   ├── metrics.json             # 基础题汇总指标
│   └── bbc_metrics.json         # 附加题汇总指标
└── 实验报告.docx                # 实验报告（Word）
```

## 运行方式

```bash
# 基础题（ECG5000 分类）
python ecg5000_classification.py

# 附加题（BBC 文本分类，需 PyTorch CPU）
python bbc_classification.py

# 生成实验报告（需先运行上面两个脚本）
python make_report.py
```

## 依赖

`numpy pandas scikit-learn matplotlib seaborn torch`（CPU 版）、`python-docx`、`nbformat`。

## 实验内容

**基础题（ECG5000 分类）**
- 有监督方法 5 类：逻辑回归、K 近邻、支持向量机、随机森林、多层感知机。
- 无监督方法 1 类：K-Means 聚类（匈牙利算法映射标签）。
- 指标：准确率、精确率、召回率、F1、分类报告。
- 可视化：类别分布、示例波形、特征相关性、学习曲线、MLP 损失、混淆矩阵、指标对比、
  优化前后对比、聚类投影等。
- 优化：超参数调优（GridSearchCV）、特征工程 + 特征选择、PCA 降维。

**附加题（BBC 文本分类）**
- 方法：LSTM（RNN）文本分类器（词嵌入 → LSTM → 时间维最大池化 → 全连接）。
- 优化：基线单层单向 LSTM vs 双向 LSTM + 池化层后 Dropout 正则化。
- 指标与可视化：准确率/精确率/召回率/F1、损失与准确率曲线、混淆矩阵、优化对比。
