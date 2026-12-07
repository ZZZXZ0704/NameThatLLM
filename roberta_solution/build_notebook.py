"""Generate the SVC-only fallback Notebook from its maintained Python modules."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
style_source = (ROOT / "stylometry.py").read_text(encoding="utf-8")
main_source = (ROOT / "submission_main.py").read_text(encoding="utf-8")
main_source = main_source.replace("from stylometry import StylometryStack\n", "")
main_source = main_source.replace('\n\nif __name__ == "__main__":\n    main()\n', "\n")

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Name That LLM · Prompt-aware stylometry\n",
                "\n",
                "The notebook recovers groups of answers to the same prompt from content-word similarity, removes the shared topic signal, and assigns distinct model labels within each recovered group. It fits on the competition training CSV and writes `/kaggle/working/submission.parquet`.\n",
                "\n",
                "The notebook is self-contained and uses only packages included in the Kaggle Python image. It does not download model files or require internet access.\n",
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

target = ROOT / "name_that_llm_submission.ipynb"
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
for index, cell in enumerate(notebook["cells"]):
    if cell["cell_type"] == "code":
        compile("".join(cell["source"]), f"notebook cell {index}", "exec")
print(f"Generated and syntax-checked {target.name}")
