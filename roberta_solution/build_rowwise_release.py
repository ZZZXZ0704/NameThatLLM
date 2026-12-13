"""Package the row-wise scoring trial for Kaggle CLI upload."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "outputs" / "kaggle_rowwise_release"
NOTEBOOK = "name_that_llm_rowwise_staged.ipynb"
METADATA = {
    "id": "sevenze/name-that-llm-rowwise-staged-cli",
    "title": "Name That LLM - Rowwise Staged CLI",
    "code_file": NOTEBOOK,
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "false",
    "competition_sources": ["name-that-llm"],
    "dataset_sources": ["prvsiyan/ntl-public-in-style-pool-v1"],
    "kernel_sources": ["sevenze/notebook71198cdac9"],
    "model_sources": [],
}


def module_source(filename):
    return (ROOT / filename).read_text(encoding="utf-8")


def definitions(filename, names):
    """Copy the tested definitions, including decorators, into the standalone Notebook."""
    source = module_source(filename)
    lines = source.splitlines(keepends=True)
    snippets = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            first = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            snippets[node.name] = "".join(lines[first - 1:node.end_lineno])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    snippets[target.id] = "".join(lines[node.lineno - 1:node.end_lineno])
    return "\n\n".join(snippets[name] for name in names)


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": source.splitlines(keepends=True)}


def main():
    style_source = module_source("stylometry.py")
    # The scoring path uses the SVC margins directly. Omit the old assignment method.
    style_tree = ast.parse(style_source)
    stack_class = next(node for node in style_tree.body if isinstance(node, ast.ClassDef)
                       and node.name == "StylometryStack")
    legacy_predict = next(node for node in stack_class.body if isinstance(node, ast.FunctionDef)
                          and node.name == "predict")
    style_lines = style_source.splitlines(keepends=True)
    del style_lines[legacy_predict.lineno - 1:legacy_predict.end_lineno]
    style_source = "".join(style_lines).replace("from scipy.optimize import linear_sum_assignment\n", "")
    style_source = style_source.replace("with prompt-aware centering and assignment", "with prompt-aware centering")

    setup = """import os
import random
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

BASE_MODEL = Path("models/roberta-base")
"""
    helpers = definitions("submission_ensemble.py", [
        "SEED", "MAX_LENGTH", "POOL_ROWS_PER_CLASS", "POOL_WEIGHT_FOR_SVC", "ROBERTA_BATCH_SIZE",
        "ROBERTA_EPOCHS", "EncodedTexts", "collate_texts", "locate_competition_data", "locate_pool_file",
        "locate_base_model", "load_pool", "predict_roberta", "standardize_rows",
    ])
    seed = definitions("train.py", ["seed_everything"])
    stage = definitions("evaluate_rowwise.py", ["new_roberta", "encode", "train_stage", "blend"])
    pipeline = definitions("submission_rowwise.py", [
        "ROW_WISE_SVC_WEIGHT", "EXPECTED_POOL_SHA256", "EXPECTED_BASE_SHA256", "require_sha256",
        "score_centered_svc", "score_staged_roberta", "main",
    ])
    about = (
        "# Name That LLM | Row-wise staged ensemble\n\n"
        "Each passage receives a label from 65% centered LinearSVC and 35% staged RoBERTa scores. "
        "The RoBERTa stage uses FacebookAI/roberta-base, the public pool, and the official training rows.\n\n"
        "Inputs: official competition data, [public in-style pool]"
        "(https://www.kaggle.com/datasets/prvsiyan/ntl-public-in-style-pool-v1) (CC BY-SA 4.0), "
        "and the official RoBERTa files from the attached preparation Notebook. "
        "The scoring run uses only local inputs and writes `/kaggle/working/submission.parquet`.\n"
    )
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": about.splitlines(keepends=True)},
            code(style_source), code("\n\n".join((setup, helpers, seed, stage, "import hashlib\n", pipeline))),
            code("main()\n"),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{NOTEBOOK} cell {index}", "exec")
    RELEASE.mkdir(parents=True, exist_ok=True)
    for name, data in ((NOTEBOOK, notebook), ("kernel-metadata.json", METADATA)):
        (RELEASE / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Prepared {METADATA['id']} in {RELEASE}")


if __name__ == "__main__":
    main()
