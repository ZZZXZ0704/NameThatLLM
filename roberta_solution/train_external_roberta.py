"""Train and validate the auxiliary-data RoBERTa branch.

Rows from the competition fit split and public pool are mixed for training;
validation prompts are held out by ``prompt_id``. The separate check split is
not used to choose epochs, model settings, or the ensemble weight.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import LabelEncoder
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from stylometry import make_group_labels
from train import SEED, grouped_split, score_predictions


PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
MODEL_PATH = PROJECT / "models" / "roberta-base"
OUTPUT = PROJECT / "outputs"
POOL_PATH = PROJECT / "external" / "ntl-public-in-style-pool-v1" / "pool_v1.parquet"
MAX_LENGTH = 256
EPOCHS = 3
POOL_ROWS_PER_CLASS = 900
AUXILIARY_WEIGHT = 0.1


class EncodedTexts(Dataset):
    """Tokenized rows with integer class IDs and per-row loss weights."""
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


def make_collate(tokenizer):
    """Pad each minibatch dynamically to its longest sequence."""
    def collate(rows):
        tokens = tokenizer.pad([{"input_ids": row["input_ids"],
                                 "attention_mask": row["attention_mask"]} for row in rows],
                               padding=True, return_tensors="pt")
        tokens["labels"] = torch.tensor([row["labels"] for row in rows], dtype=torch.long)
        tokens["weights"] = torch.tensor([row["weights"] for row in rows], dtype=torch.float32)
        return tokens
    return collate


def group_assign(logits, texts, classes):
    """Apply the same inferred-group postprocessing used by the final pipeline."""
    groups = make_group_labels(texts, k=3, similarity_cut=0.12)
    predictions = logits.argmax(axis=1)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if 1 < len(rows) <= len(classes):
            rr, cc = linear_sum_assignment(-logits[rows])
            predictions[rows[rr]] = cc
    return predictions, groups


@torch.inference_mode()
def evaluate(model, loader, frame, classes, device):
    """Score a prompt-disjoint validation frame using balanced accuracy."""
    model.eval()
    all_logits = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "weights"}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**batch).logits
        all_logits.append(logits.float().cpu().numpy())
    logits = np.concatenate(all_logits)
    predictions, groups = group_assign(logits, frame.text.tolist(), classes)
    score = score_predictions(frame, np.asarray(classes)[predictions], classes)
    return score, predictions, groups, logits


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("top4", "fullft"), default="top4")
    args = parser.parse_args(argv)
    experiment = args.variant
    batch_size = 12 if experiment == "top4" else 8
    trainable_layers = 4 if experiment == "top4" else 12
    encoder_lr = 2e-5 if trainable_layers < 12 else 1e-5

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)

    official = pd.read_csv(ROOT / "train.csv")
    train, valid, _holdout = grouped_split(official)  # Never fit on the final check split here.
    classes = sorted(official.model.unique().tolist())
    pool = pd.read_parquet(POOL_PATH, columns=["prompt_id", "model", "text"])
    lengths = pool.text.str.split().str.len()
    pool = pool[lengths.between(40, 250) & ~pool.text.str.contains("\ufffd", regex=False)]
    pool = pool[pool.model.isin(classes)].drop_duplicates("text")
    pool = pool[~pool.text.isin(set(official.text))]
    # Equal counts prevent the auxiliary corpus' class frequencies from defining priors.
    pool = pool.groupby("model", group_keys=False).sample(n=POOL_ROWS_PER_CLASS, random_state=SEED)
    pool = pool.reset_index(drop=True)

    encoder = LabelEncoder().fit(classes)
    train_texts = train.text.tolist() + pool.text.tolist()
    train_labels = encoder.transform(train.model.tolist() + pool.model.tolist())
    # Official rows have unit loss weight; pool rows are downweighted individually.
    weights = np.concatenate([np.ones(len(train), dtype=np.float32),
                              np.full(len(pool), AUXILIARY_WEIGHT, dtype=np.float32)])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    print(f"Tokenizing {len(train_texts):,} train rows and {len(valid):,} validation rows", flush=True)
    started = time.time()
    train_enc = tokenizer(train_texts, max_length=MAX_LENGTH, truncation=True, padding=False)
    valid_enc = tokenizer(valid.text.tolist(), max_length=MAX_LENGTH, truncation=True, padding=False)
    print(f"Tokenization finished in {time.time() - started:.1f}s", flush=True)
    train_dataset = EncodedTexts(train_enc, train_labels, weights)
    valid_dataset = EncodedTexts(valid_enc, encoder.transform(valid.model.tolist()),
                                 np.ones(len(valid), dtype=np.float32))
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator,
                              collate_fn=make_collate(tokenizer), num_workers=0, pin_memory=torch.cuda.is_available())
    valid_loader = DataLoader(valid_dataset, batch_size=24, shuffle=False,
                              collate_fn=make_collate(tokenizer), num_workers=0,
                              pin_memory=torch.cuda.is_available())

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH, num_labels=len(classes), id2label={i: label for i, label in enumerate(encoder.classes_)},
        label2id={label: i for i, label in enumerate(encoder.classes_)}, local_files_only=True)
    base = model.base_model
    for parameter in base.parameters():
        parameter.requires_grad = False
    for layer in base.encoder.layer[-trainable_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    encoder_parameters = [p for p in base.parameters() if p.requires_grad]
    head_parameters = list(model.classifier.parameters())
    optimizer = torch.optim.AdamW([
        {"params": encoder_parameters, "lr": encoder_lr},
        {"params": head_parameters, "lr": 8e-5},
    ], weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(1, total_steps // 12),
                                                num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_score = -1.0
    patience = 0
    history = []
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT / f"external_roberta_{experiment}_best"

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        start = time.time()
        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            labels = batch.pop("labels")
            row_weights = batch.pop("weights")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
                losses = F.cross_entropy(logits, labels, reduction="none")
                # Weighted mean keeps the learning-rate scale stable across pool sizes.
                loss = (losses * row_weights).sum() / row_weights.sum().clamp_min(1e-6)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += loss.item()
            if step % 50 == 0 or step == len(train_loader):
                print(f"epoch={epoch + 1}/{EPOCHS} step={step}/{len(train_loader)} loss={loss.item():.4f}",
                      flush=True)
        score, predictions, groups, logits = evaluate(model, valid_loader, valid, encoder.classes_, device)
        row = {"epoch": epoch + 1, "loss": epoch_loss / len(train_loader),
               "validation_balanced_accuracy": score, "elapsed_s": time.time() - start}
        history.append(row)
        print(f"epoch={epoch + 1} validation_balanced_accuracy={score:.4f} elapsed={row['elapsed_s']:.1f}s",
              flush=True)
        if score > best_score:
            best_score = score
            patience = 0
            model.save_pretrained(model_path, safe_serialization=True)
            tokenizer.save_pretrained(model_path)
            pd.DataFrame({"id": valid.id, "prompt_id": valid.prompt_id, "true": valid.model,
                          "predicted": encoder.inverse_transform(predictions)}).to_csv(
                              OUTPUT / f"external_roberta_{experiment}_validation_predictions.csv", index=False)
            np.save(OUTPUT / f"external_roberta_{experiment}_validation_logits.npy", logits)
        else:
            patience += 1
            if patience >= 2:
                break

    report = {"dataset": "prvsiyan/ntl-public-in-style-pool-v1", "pool_license": "CC BY-SA 4.0",
              "pool_rows": len(pool), "pool_rows_per_class": POOL_ROWS_PER_CLASS,
              "auxiliary_loss_weight": AUXILIARY_WEIGHT, "max_length": MAX_LENGTH,
              "batch_size": batch_size, "trainable_transformer_layers": trainable_layers,
              "validation_prompt_recovery_ari": float(__import__("sklearn.metrics", fromlist=["adjusted_rand_score"])
                                                       .adjusted_rand_score(valid.prompt_id, groups)),
              "best_validation_balanced_accuracy": best_score, "history": history, "seed": SEED,
              "model_dir": str(model_path)}
    (OUTPUT / f"external_roberta_{experiment}_metrics.json").write_text(json.dumps(report, indent=2),
                                                                             encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
