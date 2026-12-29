# -*- coding: utf-8 -*-
"""把 ecg5000_classification.py 转换为 Jupyter Notebook (.ipynb)。
以 `# ------` 分隔符为界切分代码单元，把 `# N. 标题` 提取为 Markdown 单元。"""
import re
import nbformat as nbf

SRC = "ecg5000_classification.py"
OUT = "ecg5000_classification.ipynb"

src = open(SRC, encoding="utf-8").read()
lines = src.split("\n")

sep = re.compile(r"^# -{60,}\s*$")
title = re.compile(r"^#\s*(\d+\.\s*.*)$")

# 切分为块
blocks = []
cur = []
for line in lines:
    if sep.match(line):
        blocks.append(cur)
        cur = []
    else:
        cur.append(line)
blocks.append(cur)

# blocks[0] = 文件头(编码 + docstring + 基础 import)
head = "\n".join(blocks[0]).strip("\n")
rest = blocks[1:]

nb = nbf.v4.new_notebook()
cells = []

# 标题 Markdown
cells.append(nbf.v4.new_markdown_cell(
    "# ECG5000 心电图数据集多分类实践\n\n"
    "基于多类机器学习与深度学习的心电信号 5 分类实验。\n"
    "数据集：ECG5000（UCR/UEA 时间序列分类标准数据集，140 个时间步，5 类）。"))

# 首行魔法命令 + 文件头代码
cells.append(nbf.v4.new_code_cell("%matplotlib inline\n" + head))

# 逐段：标题块 -> markdown，代码块 -> code
i = 0
while i < len(rest):
    tblock = "\n".join(rest[i]).strip()
    m = title.match(tblock)
    if m and i + 1 < len(rest):
        cblock = "\n".join(rest[i + 1]).strip("\n")
        cells.append(nbf.v4.new_markdown_cell("## " + m.group(1)))
        if cblock:
            cells.append(nbf.v4.new_code_cell(cblock))
        i += 2
    else:
        # 未识别为标题的块，直接当作代码
        if tblock:
            cells.append(nbf.v4.new_code_cell(tblock))
        i += 1

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"已生成 notebook: {OUT}，共 {len(cells)} 个单元")
