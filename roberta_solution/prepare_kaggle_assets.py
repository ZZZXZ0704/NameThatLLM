"""Copy local public model/data files into a Kaggle-uploadable input bundle.

The output is a convenience artifact and is ignored by Git. The final Notebook
reads attached files from ``/kaggle/input`` and does not call this script.
"""

from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "kaggle_assets" / "name-that-llm-assets"
MODEL_SOURCE = ROOT / "models" / "roberta-base"
POOL_SOURCE = ROOT / "external" / "ntl-public-in-style-pool-v1"


def main():
    if TARGET.exists():
        raise FileExistsError(f"Refusing to overwrite existing assets folder: {TARGET}")
    if not (MODEL_SOURCE / "model.safetensors").is_file():
        raise FileNotFoundError(MODEL_SOURCE / "model.safetensors")
    if not (POOL_SOURCE / "pool_v1.parquet").is_file():
        raise FileNotFoundError(POOL_SOURCE / "pool_v1.parquet")

    model_target = TARGET / "roberta-base"
    model_target.mkdir(parents=True)
    for name in ("config.json", "model.safetensors", "merges.txt", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json", "vocab.json"):
        source = MODEL_SOURCE / name
        if source.exists():
            shutil.copy2(source, model_target / name)
    shutil.copy2(POOL_SOURCE / "pool_v1.parquet", TARGET / "pool_v1.parquet")
    for name in ("README.md", "pool_v1_summary.json"):
        source = POOL_SOURCE / name
        if source.exists():
            shutil.copy2(source, TARGET / name)

    readme = """# Name That LLM notebook inputs

This folder is the optional external-input bundle for `name_that_llm_ensemble_submission.ipynb`.
Upload it as a Kaggle Dataset named `name-that-llm-assets`, then attach it to the competition notebook.

- `roberta-base/`: FacebookAI/roberta-base checkpoint and tokenizer files.
- `pool_v1.parquet`: public auxiliary passages used for training.
- `README.md` and `pool_v1_summary.json`: provenance, filtering, source credits, and license details.

The notebook is offline after these inputs are attached. The public passage pool is CC BY-SA 4.0;
preserve its attribution and source information when redistributing derived materials.
"""
    (TARGET / "ASSET_README.md").write_text(readme, encoding="utf-8")
    total = sum(path.stat().st_size for path in TARGET.rglob("*") if path.is_file())
    print(f"Prepared {TARGET} ({total / (1024 ** 3):.2f} GiB)")


if __name__ == "__main__":
    main()
