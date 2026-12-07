"""Train the final prompt-grouped SVC/RoBERTa blend and write a Kaggle artifact.

The script is also embedded in ``name_that_llm_ensemble_submission.ipynb`` by
``build_ensemble_notebook.py``. Keep input discovery local/offline so the same
code works with Kaggle's mounted input datasets while Internet is disabled.
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from stylometry import StylometryStack, center_features, make_group_labels


SEED = 42
# Keep these settings in sync with the selected prompt-grouped validation recipe.
MAX_LENGTH = 256
# Sample the same number of public rows from each model label.
POOL_ROWS_PER_CLASS = 900
# Per-row external-data weights; official competition rows have weight 1.
POOL_WEIGHT_FOR_SVC = 0.3
POOL_WEIGHT_FOR_ROBERTA = 0.1
# Chosen from the prompt-disjoint validation fold, not from the hidden test set.
SVC_BLEND_WEIGHT = 0.35
ROBERTA_EPOCHS = 3
ROBERTA_BATCH_SIZE = 12


class EncodedTexts(Dataset):
    def __init__(self, encodings, labels, weights):
        self.encodings = encodings
        self.labels = labels
        self.weights = weights

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.encodings["input_ids"][i],
                "attention_mask": self.encodings["attention_mask"][i],
                "labels": self.labels[i], "weights": self.weights[i]}


def collate_texts(tokenizer):
    def collate(rows):
        tokens = tokenizer.pad([{"input_ids": row["input_ids"],
                                 "attention_mask": row["attention_mask"]} for row in rows],
                               padding=True, return_tensors="pt")
        tokens["labels"] = torch.tensor([row["labels"] for row in rows], dtype=torch.long)
        tokens["weights"] = torch.tensor([row["weights"] for row in rows], dtype=torch.float32)
        return tokens
    return collate


def locate_competition_data() -> Path:
    """Find the competition CSVs locally or under Kaggle's read-only input mount."""
    configured = os.environ.get("COMPETITION_DATA_DIR")
    roots = [Path(configured)] if configured else []
    # The parent lookup supports the repository layout where this code is in
    # roberta_solution/ and locally downloaded competition files sit at repo root.
    roots.extend([Path("/kaggle/input/competitions/name-that-llm"),
                  Path("/kaggle/input/name-that-llm"), Path.cwd(), Path.cwd().parent])
    for root in roots:
        if (root / "train.csv").is_file() and (root / "test.csv").is_file():
            return root
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for train_path in kaggle_input.rglob("train.csv"):
            if (train_path.parent / "test.csv").is_file():
                return train_path.parent
    raise FileNotFoundError("Could not find competition train.csv and test.csv")


def locate_pool_file() -> Path:
    """Find the pre-attached public auxiliary pool; never download it at runtime."""
    configured = os.environ.get("POOL_DATA_PATH")
    candidates = [Path(configured)] if configured else []
    candidates.extend([Path("external/ntl-public-in-style-pool-v1/pool_v1.parquet"),
                       Path("/kaggle/input/ntl-public-in-style-pool-v1/pool_v1.parquet"),
                       Path("/kaggle/input/name-that-llm-assets/pool_v1.parquet")])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        matches = list(kaggle_input.rglob("pool_v1.parquet"))
        if matches:
            return matches[0]
    raise FileNotFoundError("Attach the public in-style pool dataset containing pool_v1.parquet")


def locate_base_model() -> Path:
    """Find an attached RoBERTa checkpoint containing weights and config files."""
    configured = os.environ.get("BASE_MODEL_DIR")
    candidates = [Path(configured)] if configured else []
    candidates.extend([Path("models/roberta-base"), Path("/kaggle/input/name-that-llm-assets/roberta-base"),
                       Path("/kaggle/input/roberta-base")])
    for candidate in candidates:
        if (candidate / "config.json").is_file() and (candidate / "model.safetensors").is_file():
            return candidate
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for config in kaggle_input.rglob("config.json"):
            if (config.parent / "model.safetensors").is_file():
                return config.parent
    raise FileNotFoundError("Attach FacebookAI/roberta-base files, including config.json and model.safetensors")


def load_pool(path: Path, classes: list[str], official: pd.DataFrame) -> pd.DataFrame:
    """Filter the public pool and take a reproducible, class-balanced sample.

    Exact competition-training text duplicates are removed before sampling.
    The original pool's README carries its provenance and CC BY-SA attribution.
    """
    pool = pd.read_parquet(path, columns=["prompt_id", "model", "text"])
    word_count = pool.text.str.split().str.len()
    pool = pool[word_count.between(40, 250) & ~pool.text.str.contains("\ufffd", regex=False)]
    pool = pool[pool.model.isin(classes)].drop_duplicates("text")
    pool = pool[~pool.text.isin(set(official.text))]
    available = pool.model.value_counts()
    n = min(POOL_ROWS_PER_CLASS, int(available.min()))
    if n < POOL_ROWS_PER_CLASS:
        print(f"Pool has fewer than {POOL_ROWS_PER_CLASS} rows for a label; using {n} per label", flush=True)
    return pool.groupby("model", group_keys=False).sample(n=n, random_state=SEED).reset_index(drop=True)


def fit_roberta(train: pd.DataFrame, pool: pd.DataFrame, base_model_path: Path, classes: list[str], device):
    """Fine-tune a sequence classifier while downweighting auxiliary passages."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)

    label_encoder = LabelEncoder().fit(classes)
    all_texts = train.text.tolist() + pool.text.tolist()
    all_labels = label_encoder.transform(train.model.tolist() + pool.model.tolist())
    row_weights = np.concatenate([np.ones(len(train), dtype=np.float32),
                                  np.full(len(pool), POOL_WEIGHT_FOR_ROBERTA, dtype=np.float32)])
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, local_files_only=True)
    encodings = tokenizer(all_texts, max_length=MAX_LENGTH, truncation=True, padding=False)
    dataset = EncodedTexts(encodings, all_labels, row_weights)
    loader = DataLoader(dataset, batch_size=ROBERTA_BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), collate_fn=collate_texts(tokenizer),
                        num_workers=0, pin_memory=device.type == "cuda")

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path, num_labels=len(classes),
        id2label={i: label for i, label in enumerate(label_encoder.classes_)},
        label2id={label: i for i, label in enumerate(label_encoder.classes_)}, local_files_only=True)
    base = model.base_model
    # Validation favored adapting the last four layers while keeping lower-level
    # language representations fixed; this is faster and less prone to overfit.
    for parameter in base.parameters():
        parameter.requires_grad = False
    for layer in base.encoder.layer[-4:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True
    model.to(device)

    encoder_parameters = [p for p in base.parameters() if p.requires_grad]
    head_parameters = list(model.classifier.parameters())
    optimizer = torch.optim.AdamW([
        {"params": encoder_parameters, "lr": 2e-5},
        {"params": head_parameters, "lr": 8e-5},
    ], weight_decay=0.01)
    total_steps = len(loader) * ROBERTA_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 12),
                                                num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(ROBERTA_EPOCHS):
        model.train()
        epoch_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            labels = batch.pop("labels")
            weights = batch.pop("weights")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
                losses = F.cross_entropy(logits, labels, reduction="none")
                # Normalize by total weight so changing pool size does not silently
                # change the overall learning-rate scale.
                loss = (losses * weights).sum() / weights.sum().clamp_min(1e-6)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += loss.item()
            if step % 100 == 0 or step == len(loader):
                print(f"RoBERTa epoch={epoch + 1}/{ROBERTA_EPOCHS} step={step}/{len(loader)} "
                      f"loss={loss.item():.4f}", flush=True)
        print(f"RoBERTa epoch={epoch + 1} mean_loss={epoch_loss / len(loader):.4f}", flush=True)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def predict_roberta(model, tokenizer, texts: list[str], device, batch_size=24):
    outputs = []
    for offset in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[offset:offset + batch_size], max_length=MAX_LENGTH, truncation=True,
                            padding=True, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**encoded).logits
        outputs.append(logits.float().cpu().numpy())
    return np.concatenate(outputs)


def standardize_rows(scores):
    """Put SVC margins and neural logits on comparable per-row scales."""
    centered = scores - scores.mean(axis=1, keepdims=True)
    return centered / (scores.std(axis=1, keepdims=True) + 1e-6)


def assign_group_labels(scores, groups, classes):
    """Apply a one-to-one assignment within each inferred prompt group.

    This is strongest when the group is a complete, single-prompt block. The
    hidden set's block completeness is not directly observable from the sample.
    """
    from scipy.optimize import linear_sum_assignment

    predictions = scores.argmax(axis=1)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if 1 < len(rows) <= len(classes):
            row_indices, class_indices = linear_sum_assignment(-scores[rows])
            predictions[rows[row_indices]] = class_indices
    return predictions


def main():
    started = time.perf_counter()
    data_dir = locate_competition_data()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    classes = sorted(train.model.unique().tolist())
    pool = load_pool(locate_pool_file(), classes, train)
    print(f"training rows: official={len(train)}, public_pool={len(pool)}, labels={len(classes)}",
          flush=True)

    # Sparse prompt-centered style classifier, with auxiliary rows downweighted.
    style_model = StylometryStack(views=("char", "word", "funcon"), C=0.2,
                                  classifier_kind="linearsvc")
    style_model.fit(train.text.tolist(), train.model.tolist(), train.prompt_id.tolist(),
                    auxiliary_frame=pool, auxiliary_weight=POOL_WEIGHT_FOR_SVC)
    style_model.release_training_features()

    # Fine-tune the last four RoBERTa layers and classifier head on official + public rows.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_model_path = locate_base_model()
    neural_model, tokenizer = fit_roberta(train, pool, base_model_path, classes, device)

    # Blend standardized scores, then solve a one-to-one label assignment per inferred prompt.
    groups = make_group_labels(test.text.tolist(), k=style_model.group_k,
                               similarity_cut=style_model.group_cut)
    centered_test = center_features(style_model._transform(test.text.tolist()), groups)
    style_scores = style_model.classifier.decision_function(centered_test)
    neural_scores = predict_roberta(neural_model, tokenizer, test.text.tolist(), device)
    if list(style_model.classes_) != list(classes) or neural_scores.shape[1] != len(classes):
        raise ValueError("Classifier labels do not align with the official training labels")
    combined_scores = (SVC_BLEND_WEIGHT * standardize_rows(style_scores) +
                       (1 - SVC_BLEND_WEIGHT) * standardize_rows(neural_scores))
    predicted_indices = assign_group_labels(combined_scores, groups, np.asarray(classes))
    predictions = np.asarray(classes)[predicted_indices]

    submission = pd.DataFrame({"id": test.id, "model": predictions})
    if submission.id.isna().any() or not submission.id.is_unique:
        raise ValueError("The submission id column must be non-null and unique")
    if submission.model.isna().any() or not set(submission.model).issubset(set(classes)):
        raise ValueError("Predicted labels do not match the 18 official model names")
    default_output = (Path("/kaggle/working/submission.parquet")
                      if Path("/kaggle/working").is_dir()
                      else Path("outputs/submission_ensemble.parquet"))
    output = Path(os.environ.get("SUBMISSION_PATH", str(default_output)))
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output, index=False)
    sizes = pd.Series(groups).value_counts()
    print(f"Saved {output}; rows={len(submission)}, inferred_prompt_groups={len(sizes)}, "
          f"largest_group={sizes.max()}, elapsed={time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
