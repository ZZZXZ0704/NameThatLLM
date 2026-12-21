# 实验记录和评估口径

[版本沿革](../README.md) · [36 号详解](../v36/README.md) · [Kaggle 提交页面](https://www.kaggle.com/competitions/name-that-llm/submissions)

## 先确定比较的是哪一批数据

| 记录 | 样本与划分 | 可以回答的问题 |
|---|---|---|
| [仓库原有 RoBERTa 方案](../../roberta_solution/README.md) | [`grouped_split`](../../roberta_solution/train.py#L45-L57) 按题号首次出现的顺序去重，用种子 42 打乱，前 90 题训练、接着 30 题验证、最后 30 题检查 | 同一切分下，稀疏分类、单独 RoBERTa 和融合各得多少 |
| [跨题原型](prototype.json) | 对题号排序后用种子 42 打乱。前 30 题封存，再 30 题验证，余下 90 题训练 | 同一验证折的 Starter、同题负例与随机负例谁更好。虽然题数相同，不能假设这批题和上一行相同 |
| [家族融合](offline/family-holdout.json) | 历史留出集为 30 道题、539 篇文章 | 小池基础视图与四路融合各改对、改错多少 |
| [18 号](offline/18-controls.json) 与 [21 号](offline/18-21.json) | 150 题按题五折。每次拟合 120 题，预测另 30 题。依照文章 ID 汇合五折后再计算平衡准确率 | 训练池、校准和文章相似度方案在相同划分下是否有帮助 |
| [35 与 36 号](offline/splits.csv) | 12 个种子各做一次完整按题五折，另有一组 `topic` 相似题集中留出 | 在同样 2,699 篇、不同题组划分下结果是否稳定 |
| [团队公榜](submissions.csv) | 由 Kaggle 对已选的 Notebook 在隐藏数据上重跑，公榜分数来自公开计分部分 | 哪个提交拿到了更高的实际公榜成绩 |

这些分数均按作者分别计算召回率后等权平均。18 类中有一类在训练集少一篇，所以平衡准确率和总答对数除以总篇数有细微差别。上述记录是历史实验。新增原仓库 RoBERTa 对照时请继续遵守 [协作指南](../../CONTRIBUTING.md) 的固定切分，保留最终检查集。

## 代码与提交的对应关系

- [submissions.csv](submissions.csv) 按北京时间排列，保留 12 次历史提交、编号、提交者、实际公榜分数和代码入口。其中 11 次有公榜成绩。空值表示没有拿到分数。`snapshot` 对应本目录的正式提交快照，`team_source` 指向原仓库队友实现，`failure_note` 指向错误说明。
- [notebooks.csv](notebooks.csv) 收录 11 份可读代码快照，包含 9 次成功评分、1 个模型准备程序和 1 个验证实验。`log_end_s` 是保留日志的末时间戳，`sample_shape` 仅为公开样例输出形状。Kaggle 私有链接可能需要参赛团队权限。
- [inputs.json](inputs.json) 按 `账号/Notebook 名/v版本号` 索引，保留当时导出的输入来源和镜像信息。未被接口锁定版本号的上游资源仍可能变化。
- [comparisons.csv](offline/comparisons.csv) 中 `mean_pct` 是各轮指标的平均值，`ensemble_pct` 是先把各轮 18 维折外分数按文章平均，再选择标签得到的指标。`correct` 对应后一种方法。`all12` 只包含常规的 12 轮，不含 `topic`。
- [author.csv](offline/author.csv) 是按作者召回率，[confusion.csv](offline/confusion.csv) 统计十二轮折外集成中两种型号相互判错的合计篇数。[audit.txt](offline/audit.txt) 是历史复核摘要，`fixed/lost` 表示新方案改对与改错的平均篇数。

### 原仓库构建差异

原仓库保存的分组版 Notebook 与公榜 43.1% 的 SevenZE v2 代码单元语法树一致。按当前构建脚本重建时，[`StylometryStack.fit`](../../roberta_solution/stylometry.py#L112-L157) 还会带上 `center_training=True` 参数及对应的条件判断。原分组版调用没有关闭此项，两份实现默认都对训练特征做中心化。复核时保留仓库原文件。

### 解释结果时的边界

重复切分仍使用同一批文章，不能视作 12 份独立测试集。配对区间按题重采样，保留同一道题的所有回答。历史选型曾使用这些开发数据，外部池的去重也参考了官方训练集。上游权重的完整训练来源未独立核实。不要把服务器验证均值写成公榜分数。

在 `kaggle_solution/` 运行 `python3 verify.py` 可离线检查原始代码摘要、输出清理、相对链接、提交映射和各轮平均值。项目不包含逐篇验证文件，无法仅凭汇总表重算新的逐篇混淆或重采样区间。
