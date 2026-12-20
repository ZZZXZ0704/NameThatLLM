# 在 Kaggle 复现一版实验

[团队首页](README.md) · [36 号详解](v36/README.md) · [输入快照](records/inputs.json) · [35 号的运行故障](v35/README.md)

## 先选目标

| 目标 | 打开文件 | 环境及依赖 |
|---|---|---|
| 最快核对数据和提交格式 | [Starter](starter/starter.ipynb) | CPU，比赛数据 |
| 比较负例采样 | [跨题原型](prototype/contrastive.ipynb) | GPU，比赛数据和 [abhishek/roberta-base](https://www.kaggle.com/datasets/abhishek/roberta-base)，仅验证 |
| 重现队友分组与逐行对照 | [分组](../roberta_solution/name_that_llm_ensemble_submission.ipynb)、[逐行](../roberta_solution/submission_rowwise.py) | GPU，比赛数据、风格池和 RoBERTa 文件，见下文 |
| 查早期冻结向量路线 | [Qwen 1.7B](qwen17/qwen17.ipynb) | GPU，比赛数据、五份数据集、Qwen3 1.7B Base |
| 复现单篇分类 | [Frozen Family v2](frozen_family/frozen-v2.ipynb)、[四路融合](family_ensemble/family-ensemble.ipynb) | GPU，比赛数据、00 输出和风格池 |
| 复现语言与相似度融合 | [16](v16/16-fusion.ipynb)、[18](v18/18-expanded.ipynb)、[21](v21/21-ridge.ipynb) | GPU，比赛数据、00 输出、风格池和开放池 |
| 比较校准版和选词版 | [35 v4](v35/35-v4.ipynb)、[36 v1](v36/36-flash.ipynb) | 双 T4，下面的完整挂载清单，评分时关闭互联网 |

这些是各自独立的 Notebook。复现 36 号时只需准备 00 的输出和对应挂载项，前面各个评分版本无须顺序运行。表中列的是建议实际运行环境。Kaggle 导出的部分历史元数据把 GPU 标为关闭，遇到 `.cuda()` 或 `.to("cuda")` 时应根据运行代码选 GPU。

## 35 和 36 号的复现顺序

1. **准备模型。** 在独立的私有 Notebook 导入 [00-checkpoints.ipynb](00_checkpoints/prepare.ipynb)，启用互联网，不挂比赛数据。它从固定 Hugging Face 版本获取 Qwen2.5 0.5B、Qwen2.5 1.5B、RoBERTa-base 和 StyleDistance，校验文件并写入 `/kaggle/working/frozen`。保存执行成功的版本。
2. **建立评分副本。** 从 GitHub 下载对应的原始 `.ipynb` 文件，导入新的私有 Kaggle Notebook。挂载 [Name That LLM 比赛数据](https://www.kaggle.com/competitions/name-that-llm/data) 和第 1 步保存的 Notebook 输出。已能访问团队原输出时也可直接挂载。使用自己的账号时，00 的来源名会与历史记录中的 `zhenghual/ntl-frozen-family-public-checkpoints` 不同。
3. **补齐下表输入。** 35 号 v4 和 36 号 v1 各有 11 个 Dataset、2 个 Notebook 输出、1 个 Model 和比赛数据。两个 Notebook 输出分别是 00 和 GLM 运行器。表中列出除 00、比赛数据外的 13 个来源。不要把 33 号专用的另一份 GLM 特征同时加进来。
4. **核对参数。** 关闭互联网，选双 T4。两版均用 `MODE='submission'`、`COMPACT=False`、`SPLIT_SEED=42`、`TOPIC_STRESS=False`。用对应文件里的 `VARIANT=35` 或 `VARIANT=36`。仅做本地训练集分折验证时，修改自己的副本为 `MODE='validation'`。保留依赖版本和摘要检查。
5. **检查执行。** 用 Save Version 完整运行。35 和 36 号先校验并离线安装 bitsandbytes 0.50.2，再做 NF4 量化测试。27B 准备阶段要求临时盘空闲超过 17 GB。双 T4 的显存、临时盘和分片读写都会影响用时。36 号应出现 `36 | Flash applied, calibration 0.60, word choice 0.22`。
6. **检查输出。** 在 Output 查看 `submission.parquet`。列名依次为 `id`、`model`，行数和 ID 顺序必须匹配当次 `test.csv`，预测标签均来自官方训练集的 18 个作者。历史公开运行只有 3 行。竞赛正式提交需选择已保存的 Notebook 版本及其输出，由 Kaggle 在隐藏数据上重新执行。公开样例行数与公榜得分没有换算关系。

### 35 号 v4 与 36 号 v1 的附加输入

| 用途 | Kaggle 来源 |
|---|---|
| 公共语料 | [风格池 v2](https://www.kaggle.com/datasets/prvsiyan/ntl-public-in-style-pool-v1/versions/2) · [开放池 v24](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool/versions/24) |
| 配对语料 | [Gemini Flash 3.7 与 3.8 v1](https://www.kaggle.com/datasets/tongyuexiao/ntl-gemini-flash-37-38-collection/versions/1) |
| 外部分类器 | [推理代码及训练分数](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code) · [分类器权重](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-weights) |
| 两个 Qwen 骨干 | [14B Base v1](https://www.kaggle.com/models/qwen-lm/qwen-3/transformers/14b-base/1) · [27B NF4](https://www.kaggle.com/datasets/takasuh168/qwen38-27b-nf4-name-that-llm) |
| GLM 训练特征 | [PB115 深度 512 v3](https://www.kaggle.com/datasets/amanatar/ntl-pb115-depth512-and-multifamily-oof-bank/versions/3) |
| GLM 运行器 | [estopadilla 的 Notebook 输出](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab) |
| GLM 量化分片 | [Flash](https://www.kaggle.com/datasets/jinghengwu/ntl-flash-iq3xxs-segs) · [GLM 5.3 A](https://www.kaggle.com/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-a) · [GLM 5.3 B](https://www.kaggle.com/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-b) |
| 断网安装包 | [bitsandbytes wheel](https://www.kaggle.com/datasets/justiniswara/bitsandbytes-wheel) |

历史记录中未注明修订号的上游输入可能发生变化。重跑时先核对代码中的文件名、字节数与摘要。若不同，应查找匹配的历史版本。项目使用了第三方公开特征、运行器和第一阶段权重，未复现上游的全部训练过程。尤其是 27B 包的训练来源和许可仍需在对外发布或复用前单独核对。[比赛规则](https://www.kaggle.com/competitions/name-that-llm/rules)

## 早期依赖的两个细节

**SevenZE 的 RoBERTa。** 两个版本沿用原仓库的 [模型准备脚本](../roberta_solution/prepare_kaggle_assets.py) 与 [构建说明](../roberta_solution/README.md)。分组版是 Notebook，逐行版从 [构建脚本](../roberta_solution/build_rowwise_release.py) 生成。历史私有准备 Notebook 的源码未另存。可复用 00 输出里的 `roberta-base` 子目录作为等价文件来源。在新副本开头先指定 `BASE_MODEL_DIR` 指向该子目录，防止自动搜索选中 Qwen 或 StyleDistance。请核对 `config.json`、分词器文件和 `model.safetensors`。逐行版要求该权重的 SHA-256 为 `5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81`，与 00 的清单一致。这个替代挂载方式尚未在 Kaggle 重新运行。

**Qwen 1.7B。** [输入快照](records/inputs.json) 中检索 `name-that-llm-qwen17-gemini-full/v1`，按 `dataset_sources` 挂载完整五项及 `model_sources` 的 1.7B Base。训练缓存需按官方 ID 对齐。测试文章由模型现场编码。此版与 35、36 号使用的 Flash 配对数据来源不同。

## 用时怎样读

[运行记录](records/notebooks.csv) 的 `log_end_s` 是保存下来的公开运行日志最后一条时间戳，单位为秒。缺日志时留空。16 号约 1 小时 14 分，18 号约 2 小时 36 分，21 号约 2 小时 32 分，35 号约 3 小时 14 分，36 号约 3 小时 34 分。这些记录不包含排队时间，也不能当作隐藏重跑时长或 GPU 额度扣减承诺。
