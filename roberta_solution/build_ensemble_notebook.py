"""Embed the final offline training/inference pipeline into a Kaggle Notebook.

Keep algorithm changes in the Python source modules and regenerate the .ipynb
instead of editing the generated code cells by hand.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
style_source = (ROOT / "stylometry.py").read_text(encoding="utf-8")
main_source = (ROOT / "submission_ensemble.py").read_text(encoding="utf-8")
main_source = main_source.replace(
    "from stylometry import StylometryStack, center_features, make_group_labels\n", "")
main_source = main_source.replace('\n\nif __name__ == "__main__":\n    main()\n', "\n")

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Name That LLM · Prompt-grouped SVC + RoBERTa\n",
                "\n",
                "This notebook fits a prompt-centered TF-IDF LinearSVC and a RoBERTa classifier, blends their standardized scores, then applies one-to-one model assignment within inferred prompt groups. It writes `/kaggle/working/submission.parquet` with `id` and `model` columns.\n",
                "\n",
                "## Kaggle inputs\n",
                "\n",
                "Attach the competition data, the public `prvsiyan/ntl-public-in-style-pool-v1` dataset, and a Kaggle Dataset containing the official FacebookAI/roberta-base files (`config.json`, `model.safetensors`, and tokenizer files) under a `roberta-base/` folder. The notebook uses local files only, so turn off internet access.\n",
                "\n",
                "The auxiliary pool is licensed CC BY-SA 4.0; credit the pool and its contributing public datasets when redistributing derived artifacts.\n",
            ],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": style_source.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": main_source.splitlines(keepends=True)},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
         "source": ["main()\n"]},
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.12"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}

target = ROOT / "name_that_llm_ensemble_submission.ipynb"
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
for index, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] == "code":
        compile("".join(cell["source"]), f"notebook cell {index}", "exec")
print(f"Generated and syntax-checked {target.name}")
