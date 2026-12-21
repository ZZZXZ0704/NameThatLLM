# Name That LLM · Kaggle 版本与实验对照

给定一篇回答，判断它来自 18 个候选模型中的哪一个。团队截至 2026 年 12 月 18 日的提交记录里，[36 号完整版](v36/36-flash.ipynb) 公榜最高，**70.6%**。[35 号 v4](v35/35-v4.ipynb) 为 **70.2%**。两版在预测时只依赖当前正文和已拟合的模型，不要求同一题的各作者恰好出现一次。

| 想了解什么 | 从这里开始 |
|---|---|
| 一篇回答怎样变成 18 个分数 | [36 号模型详解，含流程图、维度、训练目标和手算例子](v36/README.md) |
| 两个最高分版本相差在哪里 | [35 号的校准与故障修复](v35/README.md) · [36 号新增模块](v36/model.py#L1721-L1864) |
| 如何复现 | [Kaggle 运行步骤与挂载清单](REPRODUCE.md) · [四个编码器的准备程序](00_checkpoints/prepare.ipynb) |
| 数字从哪里来 | [12 次提交](records/submissions.csv) · [11 份 Notebook 的版本与代码摘要](records/notebooks.csv) · [离线证据说明](records/README.md) |

## 版本沿革

点击版本名查看该次实验的问题、做法、结果和局限。表格按技术演进排列。公榜使用平衡准确率，即先分别计算各作者的召回率，再取 18 类的算术平均。

| 版本 | 当时遇到的问题 | 主要改动 | 公榜 | 代码 |
|---|---|---|---:|---|
| [官方 Starter](starter/README.md) | 需要一个可复核的起点 | 词与字符 TF-IDF，加逻辑回归 | 32.2% | [Notebook](starter/starter.ipynb) |
| [跨题原型](prototype/README.md) | 换题后，作者风格是否仍相似 | 比较同题与随机负例，保留低于基线的结果 | 仅验证 | [Notebook](prototype/contrastive.ipynb) |
| [SevenZE 分组版](../roberta_solution/README.md) | 主题词会干扰作者识别 | LinearSVC 与 RoBERTa 融合，组内联合分配 | 43.1% | [原实现](../roberta_solution/submission_ensemble.py) |
| [SevenZE 逐行版](../roberta_solution/submission_rowwise.py) | 同题作者互斥的条件可能不成立 | 分阶段微调，逐行选最高分，SVC 仍做分组中心化 | 42.4% | [构建脚本](../roberta_solution/build_rowwise_release.py) |
| [Qwen 1.7B](qwen17/README.md) | 同系列型号容易混淆 | 冻结隐藏状态、稀疏风格特征、Flash 配对偏好 | 44.1% | [Notebook](qwen17/qwen17.ipynb) |
| [Frozen Family v2](frozen_family/README.md) | 隐藏测试的分组结构未知 | 单篇输入、四个冻结编码器、作者与家族双任务 | 50.6% | [Notebook](frozen_family/frozen-v2.ipynb) |
| [Family Ensemble](family_ensemble/README.md) | 平均向量容易漏掉篇内波动 | 两档语料与两种特征交叉组合 | 52.2% | [Notebook](family_ensemble/family-ensemble.ipynb) |
| [16 号](v16/README.md) | 单靠稠密向量容易丢掉标点和搭配 | 多个神经分类头与词语句式分支融合 | 58.7% | [Notebook](v16/16-fusion.ipynb) |
| [18 号](v18/README.md) | 语料覆盖与类别分数尺度都需检查 | 扩大神经分支训练池，按作者校准 | 61.6% | [Notebook](v18/18-expanded.ipynb) |
| [21 号](v21/README.md) | 怎样利用相似写法又不依赖其他测试文章 | 对训练文章做核岭回归，引入反向子词统计 | 62.5% | [Notebook](v21/21-ridge.ipynb) |
| [35 号 v4](v35/README.md) | 错误集中在少数型号之间 | Qwen 双路打分、GLM 逐词复核、专项分类器与折外校准 | **70.2%** | [Notebook](v35/35-v4.ipynb) |
| [36 号 v1](v36/README.md) | Flash 3.7 与 3.8 仍频繁互判 | 保留 0.60 校准，新增 0.22 权重的选词对照 | **70.6%** | [Notebook](v36/36-flash.ipynb) |

16、18、21、35、36 是实验编号。v1 至 v4 是同一方案在 Kaggle 的保存版本。未列出的实验编号中有些仅在服务器验证。公开准备程序 [00](00_checkpoints/README.md) 不参与评分。Frozen Family v1 有一次隐藏重跑报错，[保留修复过程](frozen_family/README.md)，只收录修复版代码。

## 怎样判断一次改动有没有用

**最有说服力的对照来自 18 号。** 同一实现、同一划分、同样开启校准，只切换神经分支的外部训练池，五折从 61.42% 升至 64.31%。更大的语料池也改变了来源和类别组成，仍需保留这个限定。

**最大的公榜跳升来自 21 号到 35 号。** 两者相差 7.7 个百分点，中间叠加了大模型读出、逐词复核和多个专项模块。单靠两个分数无法分解各模块的净收益。

**36 号这次公榜更高，跨题验证优势很小。** 两版在 12 次按题五折的平均分只相差约 0.003 个百分点。相似题集中留出时，35 号略高。做后续改动时，建议同时保留这两版作对照。

## 数据与维护

- 原仓库的 [RoBERTa 方案](../roberta_solution/README.md) 使用 90/30/30 道题的固定切分。这里完整保留历史实验自己的分组、种子和公榜记录，不把不同划分的分数当成同一测试集上的对照。
- `notebooks.csv` 中的 11 个快照来自团队 Kaggle 运行，新增中文导读与代码注释，清空所有输出。搜 `团队注释｜` 可以直接找到关键实现。已有 RoBERTa 代码沿用仓库内链接。
- 在本目录运行 `python3 verify.py` 可离线核对源码、记录、链接和分数。复现实验前先看 [运行说明](REPRODUCE.md)。请勿提交原文、逐篇预测、模型权重或访问凭据。
