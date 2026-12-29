# -*- coding: utf-8 -*-
"""
ECG5000 心电图数据集多分类实践（基础题）
========================================
数据集 : ECG5000 (UCR/UEA 时间序列分类标准数据集)
任务   : 5 分类 —— {1:正常, 2:R-on-T室性早搏, 3:室性早搏(PVC), 4:室上性早搏(SP), 5:未分类搏动(UB)}
方法   :
  基础题(有监督, ≥3类): 逻辑回归 / K近邻 / 支持向量机 / 随机森林 / 多层感知机(MLP)
  基础题(无监督, +1类): K-Means 聚类
内容   : 数据加载与划分、评估指标、训练过程可视化、混淆矩阵、
         选定模型的优化(特征工程 / 特征选择 / 降维 / 超参数调优)。
"""

import os
import json
import random
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 0. 环境与画图设置
# ----------------------------------------------------------------------------
import matplotlib

def _in_notebook():
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and "IPKernelApp" in shell.config
    except Exception:
        return False

if not _in_notebook():
    matplotlib.use("Agg")   # 脚本运行时无窗口，直接保存图片

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
# 注意：必须先 set_style 再设置中文字体，否则 set_style 会重置 font.sans-serif 导致中文乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = "figures"
RES_DIR = "results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

CLASS_NAMES = {
    1: "正常(Normal)",
    2: "R-on-T室性早搏",
    3: "室性早搏(PVC)",
    4: "室上性早搏(SP)",
    5: "未分类搏动(UB)",
}


def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存图片: {path}")
    return path


# ----------------------------------------------------------------------------
# 1. 数据加载与划分
# ----------------------------------------------------------------------------
def load_data(train_path="data/ECG5000_TRAIN.txt", test_path="data/ECG5000_TEST.txt"):
    """读取 ECG5000 原始文件：第一列为标签，其后 140 列为时间序列。

    UCR 官方档案的原始划分为训练 500 / 测试 4500 条。为避免与官方划分混淆，
    本实验将两个文件合并为 5000 条后，重新按 90%/10% 分层随机划分训练/测试集。
    """
    tr = np.loadtxt(train_path)
    te = np.loadtxt(test_path)
    all_data = np.vstack([tr, te])
    X_all, y_all = all_data[:, 1:], all_data[:, 0].astype(int)
    return X_all, y_all


from sklearn.model_selection import train_test_split

X_all, y_all = load_data()
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.10, random_state=SEED, stratify=y_all)
n_timesteps = X_train.shape[1]
print(f"合并后样本总数: {len(y_all)}")
print(f"训练集(90%): X={X_train.shape}, y={y_train.shape}")
print(f"测试集(10%): X={X_test.shape}, y={y_test.shape}")
print(f"时间步长: {n_timesteps}, 类别数: {len(np.unique(y_train))}")

# 用于报告的指标字典
metrics_summary = {"dataset": "ECG5000", "n_total": int(len(y_all)),
                   "n_timesteps": int(n_timesteps),
                   "n_train": int(len(y_train)), "n_test": int(len(y_test))}


# ----------------------------------------------------------------------------
# 2. 探索性数据分析 (EDA) 与可视化
# ----------------------------------------------------------------------------
# 2.1 类别分布
fig, ax = plt.subplots(figsize=(7, 4))
labels, counts = np.unique(y_train, return_counts=True)
sns.barplot(x=[CLASS_NAMES[l] for l in labels], y=counts, ax=ax, palette="viridis")
ax.set_title("训练集各类别样本数量分布")
ax.set_xlabel("类别")
ax.set_ylabel("样本数")
for i, c in enumerate(counts):
    ax.text(i, c + 10, str(c), ha="center")
fig.tight_layout()
save_fig(fig, "01_类别分布.png")

# 2.2 每个类别的示例波形
fig, axes = plt.subplots(1, 5, figsize=(18, 3.2), sharey=True)
for i, cls in enumerate(sorted(CLASS_NAMES.keys())):
    idx = np.where(y_train == cls)[0][:2]
    t = np.arange(n_timesteps)
    for j in idx:
        axes[i].plot(t, X_train[j], lw=1.0)
    axes[i].set_title(f"类别 {cls}: {CLASS_NAMES[cls]}")
    axes[i].set_xlabel("时间步")
    if i == 0:
        axes[i].set_ylabel("幅值")
fig.suptitle("ECG5000 各类别示例波形", fontsize=13)
fig.tight_layout()
save_fig(fig, "02_示例波形.png")

# 2.3 整体特征统计
fig, ax = plt.subplots(figsize=(7, 4))
sns.heatmap(pd.DataFrame(X_train).corr(), cmap="coolwarm", center=0, ax=ax)
ax.set_title("训练集特征(时间步)相关性热力图")
save_fig(fig, "03_特征相关性.png")


# ----------------------------------------------------------------------------
# 3. 构造评估函数
# ----------------------------------------------------------------------------
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             adjusted_rand_score, normalized_mutual_info_score)

def evaluate(y_true, y_pred, name, record=False):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"[{name}] 准确率={acc:.4f} 精确率(macro)={prec:.4f} "
          f"召回率(macro)={rec:.4f} F1(macro)={f1:.4f}")
    if record:
        metrics_summary[name] = {"accuracy": round(acc, 4), "precision": round(prec, 4),
                                 "recall": round(rec, 4), "f1": round(f1, 4)}
    return acc, prec, rec, f1


# ----------------------------------------------------------------------------
# 4. 有监督方法：5 类经典算法
# ----------------------------------------------------------------------------
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

supervised_models = {
    "逻辑回归 LogisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
    "K近邻 KNN": KNeighborsClassifier(n_neighbors=5),
    "支持向量机 SVM": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=SEED),
    "随机森林 RandomForest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    "多层感知机 MLP": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300,
                                    random_state=SEED),
}

preds = {}          # 保存各模型在测试集上的预测
best_model_name = None
best_acc = -1.0

from sklearn.model_selection import cross_val_score

print("\n===== 有监督方法结果 =====")
cv_accs = {}
test_accs = {}
for name, model in supervised_models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    preds[name] = y_pred
    acc, prec, rec, f1 = evaluate(y_test, y_pred, name, record=True)
    test_accs[name] = acc
    # 训练集 5 折交叉验证准确率（用于模型选择，避免测试集参与模型选择）
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
    cv_accs[name] = cv_scores.mean()
    metrics_summary[name + " (CV)"] = round(cv_scores.mean(), 4)
    print(f"    [5折CV] {name}: 平均准确率={cv_scores.mean():.4f}")
    print("    " + "-" * 60)

# 按训练集交叉验证准确率选择最优方法（并列时按定义顺序取先者）
best_model_name = max(cv_accs, key=cv_accs.get)
best_cv_acc = cv_accs[best_model_name]
best_acc = test_accs[best_model_name]
print(f"\n>>> 按训练集 5 折交叉验证选择的最优方法: {best_model_name}")
print(f"    (CV 准确率 {best_cv_acc:.4f}, 测试集准确率 {best_acc:.4f})")


# ----------------------------------------------------------------------------
# 5. 无监督方法：K-Means 对比
# ----------------------------------------------------------------------------
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment

# 标准化有利于距离型聚类
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

kmeans = KMeans(n_clusters=5, random_state=SEED, n_init=10)
kmeans.fit(X_train_scaled)
y_cluster_train = kmeans.predict(X_train_scaled)
y_cluster = kmeans.predict(X_test_scaled)

# 用匈牙利算法把聚类标签(0~4)映射到真实标签(1~5)：仅用训练集确定映射，再应用到测试集
# 注意：标签统一 +1 后构建混淆矩阵，避免标签错位
cm = confusion_matrix(y_train, y_cluster_train + 1)
row_ind, col_ind = linear_sum_assignment(-cm)
mapping = {int(col_ind[i]) + 1: int(row_ind[i]) + 1 for i in range(len(row_ind))}
y_cluster_mapped = np.array([mapping[int(c) + 1] for c in y_cluster])

ari = adjusted_rand_score(y_test, y_cluster)
nmi = normalized_mutual_info_score(y_test, y_cluster)
clust_acc = accuracy_score(y_test, y_cluster_mapped)

print("\n===== 无监督方法结果（K-Means，测试集） =====")
print(f"[K-Means] 聚类准确率(映射后)={clust_acc:.4f}  调整兰德指数ARI={ari:.4f}  NMI={nmi:.4f}")
metrics_summary["KMeans聚类"] = {"accuracy": round(clust_acc, 4), "ARI": round(ari, 4), "NMI": round(nmi, 4)}
preds["K-Means聚类"] = y_cluster_mapped


# 聚类 vs 真实标签的可视化（PCA 二维投影）
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=SEED)
X_test_2d = pca.fit_transform(X_test_scaled)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sc1 = axes[0].scatter(X_test_2d[:, 0], X_test_2d[:, 1], c=y_test, cmap="tab10", s=8, alpha=0.7)
axes[0].set_title("真实类别（PCA 二维投影）")
sc2 = axes[1].scatter(X_test_2d[:, 0], X_test_2d[:, 1], c=y_cluster, cmap="tab10", s=8, alpha=0.7)
axes[1].set_title("K-Means 聚类结果（PCA 二维投影）")
fig.colorbar(sc1, ax=axes[0]); fig.colorbar(sc2, ax=axes[1])
fig.suptitle(f"无监督 K-Means 与真实标签对比 (ARI={ari:.3f})")
fig.tight_layout()
save_fig(fig, "04_KMeans聚类对比.png")


# ----------------------------------------------------------------------------
# 6. 可视化：各方法评估指标对比
# ----------------------------------------------------------------------------
methods = list(supervised_models.keys())
metrics_matrix = pd.DataFrame({
    "准确率": [metrics_summary[m]["accuracy"] for m in methods],
    "精确率": [metrics_summary[m]["precision"] for m in methods],
    "召回率": [metrics_summary[m]["recall"] for m in methods],
    "F1": [metrics_summary[m]["f1"] for m in methods],
}, index=[m.split(" ")[0] for m in methods])

fig, ax = plt.subplots(figsize=(9, 5))
metrics_matrix.plot(kind="bar", ax=ax, rot=15)
ax.set_title("各分类方法评估指标对比")
ax.set_ylabel("得分")
ax.set_ylim(0.6, 1.0)
ax.legend(loc="lower right")
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", fontsize=8)
fig.tight_layout()
save_fig(fig, "05_指标对比.png")


# ----------------------------------------------------------------------------
# 7. 可视化：训练过程（学习曲线 + MLP 损失曲线）
# ----------------------------------------------------------------------------
from sklearn.model_selection import learning_curve

print("\n===== 绘制学习曲线（训练准确率随训练样本数变化） =====")
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()
train_sizes = np.linspace(0.2, 1.0, 5)
for i, (name, model) in enumerate(supervised_models.items()):
    ax = axes[i]
    sizes, train_scores, test_scores = learning_curve(
        model, X_train, y_train, cv=5, train_sizes=train_sizes,
        scoring="accuracy", n_jobs=1, random_state=SEED)
    ax.plot(sizes, train_scores.mean(1), "o-", label="训练集准确率")
    ax.plot(sizes, test_scores.mean(1), "s-", label="交叉验证准确率")
    ax.set_title(name.split(" ")[0])
    ax.set_xlabel("训练样本数")
    ax.set_ylabel("准确率")
    ax.set_ylim(0.5, 1.02)
    ax.legend()
axes[5].axis("off")
fig.suptitle("各方法学习曲线")
fig.tight_layout()
save_fig(fig, "06_学习曲线.png")

# MLP 的损失曲线（迭代过程）
mlp = supervised_models["多层感知机 MLP"]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(mlp.loss_curve_, lw=1.5)
ax.set_title("多层感知机(MLP)训练损失变化曲线")
ax.set_xlabel("迭代次数(epoch)")
ax.set_ylabel("损失(Loss)")
fig.tight_layout()
save_fig(fig, "07_MLP损失曲线.png")


# ----------------------------------------------------------------------------
# 8. 可视化：混淆矩阵
# ----------------------------------------------------------------------------
def plot_confusion(y_true, y_pred, title, ax=None, save_name=None):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(1, 6)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                xticklabels=[CLASS_NAMES[i] for i in range(1, 6)],
                yticklabels=[CLASS_NAMES[i] for i in range(1, 6)])
    ax.set_title(title)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    if save_name is not None:
        fig.tight_layout()
        save_fig(fig, save_name)


fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()
for i, name in enumerate(supervised_models.keys()):
    plot_confusion(y_test, preds[name], name.split(" ")[0], ax=axes[i])
# 第 6 格放 K-Means 映射后的混淆矩阵
plot_confusion(y_test, y_cluster_mapped, "K-Means聚类(映射后)", ax=axes[5])
fig.suptitle("各方法混淆矩阵（按行归一化）")
fig.tight_layout()
save_fig(fig, "08_混淆矩阵.png")


# ----------------------------------------------------------------------------
# 9. 最优方法优化
# ----------------------------------------------------------------------------
print("\n===== 最优方法优化 =====")
print(f"待优化方法: {best_model_name}")

# 找到 best_model 对应的 sklearn 对象
best_model = supervised_models[best_model_name]

# 9.1 超参数调优 (GridSearchCV)
from sklearn.model_selection import GridSearchCV
from sklearn.base import clone
from sklearn.pipeline import make_pipeline

if best_model_name == "随机森林 RandomForest":
    param_grid = {"n_estimators": [100, 200, 300],
                  "max_depth": [None, 10, 20],
                  "min_samples_split": [2, 5]}
elif best_model_name == "支持向量机 SVM":
    param_grid = {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]}
elif best_model_name == "K近邻 KNN":
    param_grid = {"n_neighbors": [3, 5, 7, 9], "metric": ["euclidean", "manhattan"]}
elif best_model_name == "逻辑回归 LogisticRegression":
    param_grid = {"C": [0.01, 0.1, 1, 10]}
else:  # MLP
    param_grid = {"hidden_layer_sizes": [(100,), (100, 50), (128, 64)],
                  "alpha": [1e-4, 1e-3]}

grid = GridSearchCV(best_model, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)
best_tuned = grid.best_estimator_
print(f"最佳超参数: {grid.best_params_}")
print(f"交叉验证最佳准确率: {grid.best_score_:.4f}")
y_pred_tuned = best_tuned.predict(X_test)
acc_tuned, prec_tuned, rec_tuned, f1_tuned = evaluate(y_test, y_pred_tuned, "超参数调优后", record=True)

# 9.2 特征工程：从时间序列提取统计特征
FEATURE_NAMES = ["均值(mean)", "标准差(std)", "最小值(min)", "最大值(max)", "中位数(median)",
                 "25分位数(p25)", "75分位数(p75)", "能量(energy)", "极差(range)",
                 "过零率(zero_cross)", "峰值位置(peak_idx)"]

def extract_features(X):
    feats = pd.DataFrame({
        "mean": X.mean(1),
        "std": X.std(1),
        "min": X.min(1),
        "max": X.max(1),
        "median": np.median(X, 1),
        "p25": np.percentile(X, 25, 1),
        "p75": np.percentile(X, 75, 1),
        "energy": (X ** 2).sum(1),
        "range": X.max(1) - X.min(1),
        "zero_cross": np.sum(np.diff(np.sign(X), axis=1) != 0, axis=1),
        "peak_idx": X.argmax(1),
    })
    return feats.values

X_train_feat = extract_features(X_train)
X_test_feat = extract_features(X_test)

# 特征选择：基于随机森林重要性选取 Top-k 特征（仅在训练集上拟合）
from sklearn.feature_selection import SelectFromModel
selector = SelectFromModel(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
                           threshold="median")
X_train_sel = selector.fit_transform(X_train_feat, y_train)
X_test_sel = selector.transform(X_test_feat)
selected_idx = selector.get_support(indices=True)
selected_names = [FEATURE_NAMES[i] for i in selected_idx]
print(f"特征工程: 原始时间步 {n_timesteps} -> 统计特征 {X_train_feat.shape[1]} -> "
      f"特征选择后 {X_train_sel.shape[1]} 维")
print(f"保留的特征: {selected_names}")
metrics_summary["selected_features"] = selected_names

model_feat = make_pipeline(StandardScaler(), clone(best_model))
model_feat.fit(X_train_sel, y_train)
y_pred_feat = model_feat.predict(X_test_sel)
acc_feat, prec_feat, rec_feat, f1_feat = evaluate(y_test, y_pred_feat, "特征工程+选择", record=True)

# 9.3 PCA 降维
pca_full = PCA(n_components=0.95, random_state=SEED)   # 保留 95% 方差
X_train_pca = pca_full.fit_transform(X_train_scaled)
X_test_pca = pca_full.transform(X_test_scaled)
print(f"PCA 降维: {n_timesteps} 维 -> {X_train_pca.shape[1]} 维 (保留 95% 方差)")

model_pca = make_pipeline(StandardScaler(), clone(best_model))
model_pca.fit(X_train_pca, y_train)
y_pred_pca = model_pca.predict(X_test_pca)
acc_pca, prec_pca, rec_pca, f1_pca = evaluate(y_test, y_pred_pca, "PCA降维", record=True)

# 9.4 优化前后对比
optimize_names = ["原始(基线)", "超参数调优", "特征工程+选择", "PCA降维"]
optimize_accs = [best_acc, acc_tuned, acc_feat, acc_pca]

fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.bar(optimize_names, optimize_accs, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
ax.set_ylim(0.85, 1.0)
ax.set_ylabel("测试集准确率")
ax.set_title(f"选定模型({best_model_name.split(' ')[0]})优化前后对比")
for b, v in zip(bars, optimize_accs):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.4f}", ha="center")
fig.tight_layout()
save_fig(fig, "09_优化前后对比.png")

# 调优后模型混淆矩阵
plot_confusion(y_test, y_pred_tuned, "超参数调优后混淆矩阵", save_name="10_优化后混淆矩阵.png")


# ----------------------------------------------------------------------------
# 10. 保存汇总指标
# ----------------------------------------------------------------------------
metrics_summary["best_method"] = best_model_name
metrics_summary["best_accuracy"] = round(best_acc, 4)
metrics_summary["best_cv_accuracy"] = round(best_cv_acc, 4)
metrics_summary["classification_report"] = classification_report(
    y_test, y_pred_tuned,
    target_names=[CLASS_NAMES[i] for i in range(1, 6)], output_dict=True)
with open(os.path.join(RES_DIR, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, ensure_ascii=False, indent=2)

print("\n===== 全部完成 =====")
print(f"汇总指标已保存至 {RES_DIR}/metrics.json")
print("\n分类报告(优化后最优模型):")
print(classification_report(y_test, y_pred_tuned, target_names=[CLASS_NAMES[i] for i in range(1, 6)]))
