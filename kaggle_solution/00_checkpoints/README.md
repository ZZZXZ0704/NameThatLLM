# 00 · 为断网评分准备四个公开编码器

[打开准备 Notebook](prepare.ipynb) · [挂载与复现](../REPRODUCE.md) · [版本总览](../README.md)

**问题。** 评分环境断网，运行时按名称下载模型会失败。即使名称相同，不同修订的词表或权重也可能改变特征值。

**做法。** 在单独的联网 Notebook 里运行，不要添加比赛数据。`manifest` 固定模型仓库、修订号、所需文件、大小和摘要。`fetch` 按文件下载并逐一校验。输出目录为 `/kaggle/working/frozen`，模型包括 Qwen2.5 0.5B、Qwen2.5 1.5B、RoBERTa-base 与 StyleDistance。

**交付。** 保存成功的版本，在后续断网 Notebook 中添加它的输出。请只挂载一份，避免同一模型被找到两次。此步骤没有公榜成绩。Git 中仅保留准备程序，未包含权重。
