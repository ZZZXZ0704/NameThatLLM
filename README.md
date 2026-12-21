# Name That LLM

本仓库用于 Kaggle **Name That LLM** 代码赛：根据一段回答识别生成它的 18 个模型之一。

**Kaggle 公榜**　截至 2026 年 12 月 18 日，团队提交的 [36 号完整版](kaggle_solution/v36/36-flash.ipynb) 得到 **70.6%**，[35 号 v4](kaggle_solution/v35/35-v4.ipynb) 得到 **70.2%**。从 [版本沿革与实验对照](kaggle_solution/README.md) 查阅每次改动的动机，或直接阅读 [36 号模型详解](kaggle_solution/v36/README.md) 和 [Kaggle 复现指南](kaggle_solution/REPRODUCE.md)。

**原 RoBERTa 方案的本地验证**　按 `prompt_id` 切分的验证集 balanced accuracy 为 **60.93%**，另一组 30 个 prompt 的检查集为 **56.67%**。融合权重在验证集上选择，因此 60.93% 是调参后的验证分数。公榜和本地结果使用不同数据。Balanced accuracy 是 18 个类别召回率的平均值。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [`kaggle_solution/`](kaggle_solution/README.md) | 按版本整理的 Kaggle 代码、35 与 36 号对照、训练与推理说明 |
| `roberta_solution/stylometry.py` | 稀疏文本特征、prompt 分组、特征中心化和分类器 |
| `roberta_solution/train.py` | 固定分组切分、评分函数和早期 RoBERTa 实验 |
| `roberta_solution/train_external_roberta.py` | 使用公开辅助语料的 RoBERTa 实验 |
| `roberta_solution/submission_ensemble.py` | LinearSVC 与 RoBERTa 融合方案的源码 |
| `roberta_solution/build_ensemble_notebook.py` | 从 Python 源码生成离线 Kaggle Notebook |
| `roberta_solution/name_that_llm_ensemble_submission.ipynb` | Kaggle Notebook 提交文件 |
| `roberta_solution/README.md` | 实验结果、参数和本地运行说明 |
| `CONTRIBUTING.md` | 协作、数据和验证流程 |

以下环境与运行步骤适用于 [RoBERTa 融合方案](roberta_solution/README.md)，采用按 `prompt_id` 的 90/30/30 切分。35、36 号使用按题五折，划分和提交记录见 [评估口径](kaggle_solution/records/README.md)。

## 本地环境

需安装 Python 3.12–3.14 和 [uv](https://docs.astral.sh/uv/)。在 PowerShell 中从仓库根目录执行：

```powershell
Set-Location .\roberta_solution
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
uv sync --group train --python 3.14
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

依赖锁定文件为 `roberta_solution/uv.lock`。虚拟环境、包缓存和模型文件保存在项目目录下，Git 会忽略这些本地产物。

## 数据与模型文件

出于比赛数据条款和仓库体积考虑，比赛文件不会提交到 Git。加入比赛并接受条款后，从 Kaggle 下载 `train.csv`、`test.csv` 和 `sample_submission.parquet`，放在仓库根目录。根目录 `.gitignore` 已排除这些文件。

复现实验还需要：

- `roberta_solution/external/ntl-public-in-style-pool-v1/pool_v1.parquet`
- `roberta_solution/models/roberta-base/` 中的公开 FacebookAI/roberta-base 权重和 tokenizer 文件

这两个目录也不会提交到 Git。辅助语料来自 [Kaggle 公开数据集](https://www.kaggle.com/datasets/prvsiyan/ntl-public-in-style-pool-v1)，许可为 **CC BY-SA 4.0**；使用和分享衍生产物时保留其 README 中的来源与署名信息。[RoBERTa-base 模型页](https://huggingface.co/FacebookAI/roberta-base)标注为 MIT 许可。

## 复现实验

从 `roberta_solution/` 运行：

```powershell
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
uv run python evaluate_stylometry.py
uv run python evaluate_external_pool.py
uv run python evaluate_external_solvers.py
uv run python train_external_roberta.py --variant top4
uv run python evaluate_external_ensemble.py --variant top4
uv run python evaluate_external_holdout.py
```

各实验的 JSON 指标和逐行预测保存在 `outputs/`，该目录不会提交到 Git。检查集仅作为最终参考，不应在看过其分数后继续调整超参数。

## Kaggle Notebook 提交

比赛的 [Code Requirements](https://www.kaggle.com/competitions/name-that-llm/overview/code-requirements) 要求通过 Notebook 提交、评分时关闭 Internet、运行不超过 9 小时，并允许使用免费且公开的外部数据和预训练模型。提交文件须为 `submission.parquet`。

使用 [融合版 Notebook](roberta_solution/name_that_llm_ensemble_submission.ipynb) 时，先在 Kaggle 输入面板挂载比赛数据、公开辅助语料和 RoBERTa 模型。Notebook 只读取已挂载文件，不会在评分时下载数据或权重。编辑 `submission_ensemble.py` 后，使用 `uv run python build_ensemble_notebook.py` 重新生成 Notebook；不要手动修改生成的代码单元。

## 许可证

本仓库原创代码暂未指定开源许可证；对外复用前请维护者先确定代码许可。外部语料和预训练模型各自保留其原始许可证。本仓库不会包含比赛数据、Kaggle 凭据、模型权重或下载的数据集。
