# 协作指南

欢迎协助改进 Name That LLM 方案。请让改动可复现、易审查，并明确说明验证证据。

## 开始协作

1. 从 `main` 创建功能分支，通过 Pull Request 合并。
2. 在 `roberta_solution/` 中执行 `uv sync --group train --python 3.14`。
3. 按根目录 `README.md` 准备比赛数据和可选公开资源；不要将它们加入 Git。

## 源码与生成文件

- 主要算法源码位于 `roberta_solution/*.py`。
- 修改 Python 源码后，使用 `build_notebook.py` 或 `build_ensemble_notebook.py` 重建对应 Notebook。
- 不要直接编辑生成 Notebook 的代码单元。提交时清空 Notebook 输出，避免把比赛样本或预测结果写入仓库。
- 不要提交模型权重、数据集、验证预测、训练检查点、包缓存和虚拟环境；`.gitignore` 已排除这些文件。

## 验证规范

- 使用 `train.py` 中按 `prompt_id` 固定划分的 90/30/30 协议。
- 在 30 个 prompt 的验证集上选择参数。不要逐行随机拆分，因为同题回答会造成主题信息泄漏。
- 另一组 30 个 prompt 作为最终检查集；看过该分数后不要继续用它选参数。
- 报告 balanced accuracy（18 个类别召回率的平均值）、随机种子、数据配置，并注明分数来自验证集还是检查集。
- 若修改 prompt 分组或组内一对一标签指派，请说明假设，并同时报告 prompt 分组恢复质量和分类分数。

## Pull Request 提交前

从 `roberta_solution/` 运行以下命令重建 Notebook 并进行 Python 语法检查：

```powershell
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
uv run python build_ensemble_notebook.py
uv run python -c "from pathlib import Path; [compile(p.read_text(encoding='utf-8'), str(p), 'exec') for p in Path('.').glob('*.py')]; print('Python syntax OK')"
```

如果改动影响预测行为，请在 PR 描述中附上对应的 prompt 分组验证结果。不要附比赛数据或逐行预测文件。

## 数据与代码许可

公开辅助语料遵循 CC BY-SA 4.0，来源归属记录在其 README 中；RoBERTa-base 预训练权重遵循模型页所列许可。本仓库原创代码尚未选择许可证，未经维护者确认，不要将其用于本协作项目以外的再发布。
