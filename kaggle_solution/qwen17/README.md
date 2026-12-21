# Qwen3 1.7B · 冻结向量与配对修正

[打开 Notebook](qwen17.ipynb) · [下一步，Frozen Family](../frozen_family/README.md) · [版本总览](../README.md)

**问题。** 队友的 [分组方案](../../roberta_solution/README.md) 公榜 43.1%，[逐行方案](../../roberta_solution/submission_rowwise.py) 为 42.4%。后者仍在 SVC 里使用估计题组，同时改变了权重和训练阶段，二者不能单独测出匈牙利分配的作用。我们想增加对相近型号有区分力的正文信息。

**改动。** `cached_layers` 按官方 ID 对齐公开训练向量，核对标签。测试文章没有可直接查用的标签或缓存，`extract_qwen` 用挂载的 Qwen3 1.7B Base 现场编码。以官方文章作锚点检查两种特征提取是否一致。再融合稀疏文风特征和迁移特征，`refine_pair` 用同题配对语料学习的偏好修正 Gemini 3.7 与 3.8 Flash 的相对分数。

**结果与后续。** 提交 59852362 的公榜为 **44.1%**。此版仍用 `infer_questions` 和 `label_assignment`。如果估计题组中出现同一个作者两次，互斥分配可能强制改错其中一篇。后续从 Frozen Family 开始用单篇独立推理，保留训练阶段的题号信息。
