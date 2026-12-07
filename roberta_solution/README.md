# Name That LLM: prompt-grouped attribution

This project contains the experiments, validation results, an isolated `uv` environment, and two Kaggle notebooks. The best prompt-grouped validation result so far is **60.93% balanced accuracy** from a 35% stylometry SVM + 65% RoBERTa score blend. On a separate 30-prompt check it reached **56.67%**, so the >60% result is promising but not yet stable across prompt splits.

## Environment

Run PowerShell commands from this directory. The project supports Python 3.12–3.14. Python 3.14 and the CUDA PyTorch wheel were used on an NVIDIA RTX 5060 Laptop GPU with 8 GB VRAM.

```powershell
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
uv sync --group train --python 3.14
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Model files, public data, package cache, and prepared Kaggle assets live under this project directory.

## Validation setup and best result

`grouped_split` divides the competition training data by `prompt_id`: 90 prompts for fitting, 30 prompts for validation, and 30 prompts for a separate check. The metric is balanced accuracy: the mean recall over the 18 model labels. No prompt is shared across these splits.

The best blend uses:

- 16,200 auxiliary passages from `prvsiyan/ntl-public-in-style-pool-v1`, sampled at 900 per label.
- A prompt-centered char/word/function-word TF-IDF LinearSVC (auxiliary row weight 0.3).
- RoBERTa-base fine-tuning of the last four transformer layers and classification head (auxiliary loss weight 0.1).
- Row-standardized model scores blended as `0.35 * SVC + 0.65 * RoBERTa`.
- Topic-similarity prompt grouping and a one-to-one Hungarian label assignment within each group.

Results on seed 42:

| Evaluation | Balanced accuracy | Prompt recovery ARI |
| --- | ---: | ---: |
| 30-prompt validation fold | **60.93%** | 0.996 |
| Separate 30-prompt check | **56.67%** | 0.925 |

The standalone RoBERTa model scored 44.81% on validation; the standalone SVC score in the blend evaluation was 54.63%. A full 12-layer fine-tune was slower and gave a slightly lower best blend score (60.74%), so the final notebook uses the top-four-layer model. The validation fold was used to select the blend weight; treat the second split as a guardrail, not as a second tuning set.

The auxiliary data is licensed **CC BY-SA 4.0** and its README preserves source attribution. Keep that attribution when sharing derived assets. The included pool has no exact text overlap with competition training rows after filtering.

## Reproduce the experiments

```powershell
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
uv run python evaluate_stylometry.py
uv run python evaluate_external_pool.py
uv run python evaluate_external_solvers.py
uv run python train_external_roberta.py --variant top4
uv run python evaluate_external_ensemble.py --variant top4
uv run python evaluate_external_holdout.py
```

The slower full-layer comparison can be rerun with `--variant fullft`; it reached 48.70% RoBERTa-only and 60.74% blended validation accuracy.

These scripts write metrics and row-level predictions under `outputs/`. The training run that produced the blend used the 90-prompt fit fold, 30-prompt validation fold, and auxiliary pool. On this machine, running the final submission pipeline with the full 2,699 official rows, 16,200 pool rows, and three RoBERTa epochs took about **6.2 minutes** (including feature building and inference on the downloaded three-row test preview).

The larger 75.8k-row public pool mentioned in community material could not be fetched from this machine because the sandbox blocks the KaggleHub/PyPI network request. The local validation result uses only the included 38.6k-row pool, sampled to 16.2k rows for training.

## Kaggle submission notebook

The stronger notebook is [name_that_llm_ensemble_submission.ipynb](name_that_llm_ensemble_submission.ipynb). It embeds the feature and training code, trains on all competition training rows, and writes `/kaggle/working/submission.parquet`. It runs offline after its inputs are attached.

For Kaggle, attach:

1. The `name-that-llm` competition data.
2. The prepared `kaggle_assets/name-that-llm-assets` folder as a Kaggle Dataset (or attach the public pool and RoBERTa-base model separately). The bundle is about 0.48 GiB and contains `pool_v1.parquet` and `roberta-base/`.
3. A GPU accelerator for practical run time. CPU execution is supported but will be much slower.

The older [name_that_llm_submission.ipynb](name_that_llm_submission.ipynb) is the lighter SVC-only baseline. Regenerate notebooks after source changes with:

```powershell
uv run python build_notebook.py
uv run python build_ensemble_notebook.py
```

## Local submission smoke run

```powershell
$env:UV_CACHE_DIR = "$PWD/.uv-cache"
$env:COMPETITION_DATA_DIR = (Resolve-Path ..).Path
$env:SUBMISSION_PATH = "$PWD/outputs/submission_ensemble_smoke.parquet"
uv run python submission_ensemble.py
```

The resulting Parquet schema is `id, model`, matching the competition's expected submission format.
