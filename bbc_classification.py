# -*- coding: utf-8 -*-
"""
BBC 新闻文本分类（附加题：深度学习）
=====================================
数据集 : BBC News（mlg.ucd.ie），2225 篇新闻文档，5 个类别：
         business / entertainment / politics / sport / tech
任务   : 文本分类
方法   : 深度学习 —— LSTM（RNN）文本分类器（基线 LSTM 与 优化 LSTM 对比）
内容   : 数据加载与预处理、词表构建、训练/验证/测试划分、模型训练、
         评估指标、训练过程可视化、混淆矩阵、模型优化。
"""

import os
import json
import re
import random
import warnings
from collections import Counter

import numpy as np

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
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")
# 先 set_style 再设字体，避免 set_style 重置字体导致中文乱码
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = "figures_bbc"
RES_DIR = "results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

CLASS_NAMES = ["business", "entertainment", "politics", "sport", "tech"]
CLASS_NAMES_CN = ["商业(business)", "娱乐(entertainment)", "政治(politics)", "体育(sport)", "科技(tech)"]

MAX_VOCAB = 8000
MAX_LEN = 200


def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存图片: {path}")
    return path


# ----------------------------------------------------------------------------
# 1. 数据加载
# ----------------------------------------------------------------------------
def load_bbc(data_root="data/bbc/bbc"):
    texts, labels = [], []
    for ci, cls in enumerate(CLASS_NAMES):
        folder = os.path.join(data_root, cls)
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith(".txt"):
                continue
            with open(os.path.join(folder, fname), encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
                labels.append(ci)
    return texts, np.array(labels)


texts, y = load_bbc()
print(f"文档总数: {len(texts)}, 类别数: {len(CLASS_NAMES)}")
for ci, cls in enumerate(CLASS_NAMES):
    print(f"  {cls}: {(y == ci).sum()} 篇")


# ----------------------------------------------------------------------------
# 2. 探索性分析（EDA）
# ----------------------------------------------------------------------------
doc_lens = [len(re.findall(r"[a-z0-9']+", t.lower())) for t in texts]

fig, ax = plt.subplots(figsize=(7, 4))
counts = [(y == ci).sum() for ci in range(5)]
sns.barplot(x=CLASS_NAMES_CN, y=counts, ax=ax, palette="viridis")
ax.set_title("BBC 数据集各类别文档数量分布")
ax.set_xlabel("类别")
ax.set_ylabel("文档数")
for i, c in enumerate(counts):
    ax.text(i, c + 5, str(c), ha="center")
fig.tight_layout()
save_fig(fig, "01_类别分布.png")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(doc_lens, bins=40, color="#4C72B0")
ax.set_title("文档词数分布")
ax.set_xlabel("词数")
ax.set_ylabel("文档数")
fig.tight_layout()
save_fig(fig, "02_文档长度分布.png")


# ----------------------------------------------------------------------------
# 3. 划分训练/测试集（分层）
# ----------------------------------------------------------------------------
from sklearn.model_selection import train_test_split

X_tr80, X_te, y_tr80, y_te = train_test_split(
    texts, y, test_size=0.20, random_state=SEED, stratify=y)
# 训练集内部再按 85%/15% 划分训练/验证（在构建词表之前，保证验证集不参与词表构建）
X_tr, X_val, y_tr_l, y_val_l = train_test_split(
    X_tr80, y_tr80, test_size=0.15, random_state=SEED, stratify=y_tr80)
print(f"\n训练集(80%): {len(X_tr80)} 篇, 验证集: {len(X_val)} 篇, 测试集: {len(X_te)} 篇")


def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())


# 词表仅基于真实训练文本(1513 篇)构建，验证/测试集不参与词表构建
counter = Counter()
for t in X_tr:
    counter.update(tokenize(t))
vocab = ["<PAD>", "<UNK>"] + [w for w, _ in counter.most_common(MAX_VOCAB - 2)]
word2idx = {w: i for i, w in enumerate(vocab)}
print(f"词表大小: {len(vocab)}（含 <PAD>/<UNK>）")


def encode(text):
    ids = [word2idx.get(t, 1) for t in tokenize(text)[:MAX_LEN]]
    ids += [0] * (MAX_LEN - len(ids))
    return ids


X_tr_ids = np.array([encode(t) for t in X_tr])
X_val_ids = np.array([encode(t) for t in X_val])
X_te_ids = np.array([encode(t) for t in X_te])


# ----------------------------------------------------------------------------
# 4. 深度学习模型：LSTM 文本分类器（PyTorch）
# ----------------------------------------------------------------------------
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

torch.manual_seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n设备: {device}")


class TextLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_size=128, num_layers=1,
                 num_classes=5, dropout=0.0, bidirectional=False, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers, batch_first=True,
                            dropout=dropout, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * (2 if bidirectional else 1), num_classes)

    def forward(self, x):
        lengths = (x != 0).sum(dim=1).cpu()  # 每条样本的实际长度（非 <PAD> 词数）
        emb = self.embedding(x)              # (batch, seq_len, embed_dim)
        packed = pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)    # LSTM 只处理有效词，避免 PAD 干扰（含双向反向 LSTM）
        out, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=x.size(1))
        pooled = out.max(dim=1).values       # 时间维最大池化（padding 位置为 0）
        return self.fc(self.dropout(pooled))


def to_tensor(X, y):
    return (torch.tensor(X, dtype=torch.long),
            torch.tensor(y, dtype=torch.long))


X_tr_t, y_tr_t = to_tensor(X_tr_ids, y_tr_l)
X_val_t, y_val_t = to_tensor(X_val_ids, y_val_l)
X_te_t, y_te_t = to_tensor(X_te_ids, y_te)


def train_model(model, name, lr=1e-3, epochs=25, batch_size=64):
    model = model.to(device)
    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
        history["train_loss"].append(total_loss / total)
        history["train_acc"].append(correct / total)

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t.to(device))
            v_loss = criterion(val_out, y_val_t.to(device)).item()
            v_acc = (val_out.argmax(1).cpu() == y_val_t).float().mean().item()
        history["val_loss"].append(v_loss)
        history["val_acc"].append(v_acc)
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        test_out = model(X_te_t.to(device))
        y_pred = test_out.argmax(1).cpu().numpy()
    return model, history, y_pred, best_val_acc


# ----------------------------------------------------------------------------
# 5. 评估函数
# ----------------------------------------------------------------------------
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)

def evaluate(y_true, y_pred, name, record=False):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"[{name}] 准确率={acc:.4f} 精确率(macro)={prec:.4f} "
          f"召回率(macro)={rec:.4f} F1(macro)={f1:.4f}")
    if record:
        bbc_metrics[name] = {"accuracy": round(acc, 4), "precision": round(prec, 4),
                             "recall": round(rec, 4), "f1": round(f1, 4)}
    return acc, prec, rec, f1


bbc_metrics = {"dataset": "BBC News", "n_docs": int(len(texts)),
               "n_classes": len(CLASS_NAMES),
               "classes": CLASS_NAMES,
               "n_train": int(len(X_tr80)), "n_test": int(len(X_te)),
               "n_train_fit": int(len(X_tr_ids)), "n_val": int(len(X_val_ids)),
               "max_vocab": len(vocab), "max_len": MAX_LEN,
               "n_truncated": int(sum(1 for l in doc_lens if l > MAX_LEN)),
               "truncation_ratio": round(sum(1 for l in doc_lens if l > MAX_LEN) / len(texts), 4)}


# ----------------------------------------------------------------------------
# 6. 训练：基线 LSTM vs 优化 LSTM
# ----------------------------------------------------------------------------
print("\n===== 基线 LSTM =====")
base_model = TextLSTM(vocab_size=len(vocab), hidden_size=128, num_layers=1)
model_base, hist_base, y_pred_base, val_base = train_model(base_model, "LSTM(基线)", lr=1e-3)
evaluate(y_te, y_pred_base, "LSTM(基线)", record=True)

print("\n===== 优化 LSTM（双向 + Dropout） =====")
opt_model = TextLSTM(vocab_size=len(vocab), hidden_size=128, num_layers=1,
                     dropout=0.5, bidirectional=True)
model_opt, hist_opt, y_pred_opt, val_opt = train_model(opt_model, "LSTM(优化)", lr=1e-3)
evaluate(y_te, y_pred_opt, "LSTM(优化)", record=True)


# ----------------------------------------------------------------------------
# 7. 可视化：训练过程与结果
# ----------------------------------------------------------------------------
def plot_confusion(y_true, y_pred, title, save_name):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(5)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax.set_title(title)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    fig.tight_layout()
    save_fig(fig, save_name)


fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, (hist, name) in zip(axes, [(hist_base, "基线 LSTM"), (hist_opt, "优化 LSTM")]):
    ax.plot(hist["train_loss"], label="训练损失", lw=1.5)
    ax.plot(hist["val_loss"], label="验证损失", lw=1.5)
    ax.set_title(f"{name} 损失曲线")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
fig.tight_layout()
save_fig(fig, "03_LSTM损失曲线.png")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, (hist, name) in zip(axes, [(hist_base, "基线 LSTM"), (hist_opt, "优化 LSTM")]):
    ax.plot(hist["train_acc"], label="训练准确率", lw=1.5)
    ax.plot(hist["val_acc"], label="验证准确率", lw=1.5)
    ax.set_title(f"{name} 准确率曲线")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.3, 1.02)
    ax.legend()
fig.tight_layout()
save_fig(fig, "04_LSTM准确率曲线.png")

plot_confusion(y_te, y_pred_opt, "优化 LSTM 混淆矩阵", "05_LSTM混淆矩阵.png")

# 基线 vs 优化 对比柱状图
fig, ax = plt.subplots(figsize=(7, 4))
methods = ["LSTM(基线)", "LSTM(优化)"]
accs = [bbc_metrics[m]["accuracy"] for m in methods]
bars = ax.bar(methods, accs, color=["#4C72B0", "#55A868"])
ax.set_ylim(0.8, 1.0)
ax.set_ylabel("测试集准确率")
ax.set_title("LSTM 优化前后对比")
for b, v in zip(bars, accs):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.4f}", ha="center")
fig.tight_layout()
save_fig(fig, "06_优化前后对比.png")


# ----------------------------------------------------------------------------
# 8. 保存汇总
# ----------------------------------------------------------------------------
bbc_metrics["classification_report"] = classification_report(
    y_te, y_pred_opt, target_names=CLASS_NAMES, output_dict=True)
with open(os.path.join(RES_DIR, "bbc_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(bbc_metrics, f, ensure_ascii=False, indent=2)

print("\n===== 全部完成 =====")
print(f"汇总指标已保存至 {RES_DIR}/bbc_metrics.json")
print("\n分类报告（优化 LSTM）:")
print(classification_report(y_te, y_pred_opt, target_names=CLASS_NAMES))
