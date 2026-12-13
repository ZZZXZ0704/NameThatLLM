"""Compare row-wise classifiers on identical prompt-disjoint folds.

Scores are saved per fold so the SVC and RoBERTa jobs can run separately.
Every classifier uses argmax; validation labels do not choose neural epochs.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from stylometry import FUNCTION_WORDS, WORD_RE, StylometryStack, center_features, make_group_labels
from submission_ensemble import (
    MAX_LENGTH, POOL_WEIGHT_FOR_ROBERTA, POOL_WEIGHT_FOR_SVC, ROBERTA_BATCH_SIZE, ROBERTA_EPOCHS, SEED,
    EncodedTexts, collate_texts, load_pool, predict_roberta, standardize_rows,
)
from train import seed_everything


PROJECT = Path(__file__).resolve().parent
BASE_MODEL = PROJECT / "models" / "roberta-base"
POOL_FILE = PROJECT / "external" / "ntl-public-in-style-pool-v1" / "pool_v1.parquet"
OUTPUT = PROJECT / "outputs" / "rowwise_cv_v1"
PUNCTUATION = tuple(",;:!?-–—…'‘’\"“”()")
SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")


def style_statistics(texts):
    """Measure length, sentence structure, function words and punctuation per passage."""
    rows = []
    for passage in texts:
        words = WORD_RE.findall(passage)
        lower = [word.lower() for word in words]
        word_count = max(len(words), 1)
        sentence_lengths = [len(WORD_RE.findall(part)) for part in SENTENCE_END.split(passage)]
        sentence_lengths = [length for length in sentence_lengths if length] or [0]
        rows.append([
            np.log1p(len(words)), np.log1p(len(sentence_lengths)),
            np.mean(sentence_lengths), np.std(sentence_lengths),
            sum(map(len, words)) / word_count,
            len(set(lower)) / word_count,
            sum(word in FUNCTION_WORDS for word in lower) / word_count,
            sum(word[0].isupper() for word in words) / word_count,
            sum(char.isdigit() for char in passage) / max(len(passage), 1),
            *(passage.count(mark) / word_count for mark in PUNCTUATION),
        ])
    return np.asarray(rows, dtype=np.float32)


def stress_mask(valid, classes, fold):
    """Keep unequal fractions per label and break up complete prompt groups."""
    rng = np.random.default_rng(SEED + fold)
    keep_rates = rng.permutation(np.linspace(0.35, 0.9, len(classes)))
    kept = np.zeros(len(valid), dtype=bool)
    for label, rate in zip(classes, keep_rates):
        positions = np.flatnonzero(valid.model.to_numpy() == label)
        kept[rng.choice(positions, size=max(1, round(len(positions) * rate)), replace=False)] = True
    return kept


def svc_scores(train, valid, pool, kept, classes):
    model = StylometryStack(views=("char", "word", "funcon"), C=0.2, classifier_kind="linearsvc")
    model.fit(train.text.tolist(), train.model.tolist(), train.prompt_id.tolist(), auxiliary_frame=pool,
              auxiliary_weight=POOL_WEIGHT_FOR_SVC, fit_classifier=False, center_training=False)
    raw_train = model._training_features
    raw_valid = model._transform(valid.text.tolist())
    weights = np.r_[np.ones(len(train)), np.full(len(pool), POOL_WEIGHT_FOR_SVC)]
    labels = model._training_labels
    groups = [f"official::{group}" for group in train.prompt_id] + [f"pool::{group}" for group in pool.prompt_id]
    centered_valid = center_features(raw_valid, make_group_labels(valid.text.tolist()))
    stress_valid = center_features(raw_valid[kept], make_group_labels(valid.loc[kept, "text"].tolist()))
    clf = LinearSVC(C=0.2, max_iter=3000, class_weight="balanced", dual="auto", random_state=SEED)
    clf.fit(center_features(raw_train, groups), labels, sample_weight=weights)
    if list(clf.classes_) != list(classes):
        raise ValueError("The SVC score columns do not match the benchmark labels.")
    results = {"svc_centered": clf.decision_function(centered_valid),
               "stress_svc_centered": clf.decision_function(stress_valid)}
    clf.fit(raw_train, labels, sample_weight=weights)
    results["svc_raw"] = clf.decision_function(raw_valid)

    stat_train = style_statistics(train.text.tolist() + pool.text.tolist())
    scaler = StandardScaler().fit(stat_train[:len(train)])

    def add_statistics(ngrams, stats):
        # Limit each standardized coordinate so a rare mark cannot dominate the n-grams.
        block = 0.25 * np.clip(scaler.transform(stats), -4.0, 4.0)
        return sparse.hstack([ngrams, sparse.csr_matrix(block)], format="csr")

    clf.fit(add_statistics(raw_train, stat_train), labels, sample_weight=weights)
    results["svc_raw_stats"] = clf.decision_function(add_statistics(raw_valid, style_statistics(valid.text)))
    return results


def new_roberta(classes, device, base_model_path=BASE_MODEL):
    seed_everything(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_path, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id={label: index for index, label in enumerate(classes)}, local_files_only=True,
    )
    model.base_model.requires_grad_(False)
    for layer in model.base_model.encoder.layer[-4:]:
        layer.requires_grad_(True)
    return model.to(device)


def encode(tokenizer, frame, classes):
    tokens = tokenizer(frame.text.tolist(), max_length=MAX_LENGTH, truncation=True, padding=False)
    return tokens, pd.Categorical(frame.model, categories=classes).codes.astype(np.int64)


def mix_encodings(official, pool):
    official_tokens, official_labels = official
    pool_tokens, pool_labels = pool
    tokens = {key: rows + pool_tokens[key] for key, rows in official_tokens.items()}
    labels = np.r_[official_labels, pool_labels]
    weights = np.r_[np.ones(len(official_labels)), np.full(len(pool_labels), POOL_WEIGHT_FOR_ROBERTA)]
    return tokens, labels, weights


def train_stage(model, tokenizer, tokens, labels, weights, device, name, lr_scale=1.0):
    seed_everything(SEED)
    loader = DataLoader(EncodedTexts(tokens, labels, weights), batch_size=ROBERTA_BATCH_SIZE, shuffle=True,
                        collate_fn=collate_texts(tokenizer), generator=torch.Generator().manual_seed(SEED),
                        pin_memory=device.type == "cuda")
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": [param for param in model.base_model.parameters() if param.requires_grad], "lr": 2e-5 * lr_scale},
        {"params": model.classifier.parameters(), "lr": 8e-5 * lr_scale},
    ], weight_decay=0.01)
    steps = len(loader) * ROBERTA_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, steps // 12), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for epoch in range(ROBERTA_EPOCHS):
        started = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        model.train()
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            target = batch.pop("labels")
            weight = batch.pop("weights")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                losses = F.cross_entropy(model(**batch).logits, target, reduction="none")
                loss = (losses * weight).sum() / weight.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            loss_sum += loss.detach()
        print(f"{name}, epoch {epoch + 1}: loss={loss_sum.item() / len(loader):.3f}, "
              f"{time.perf_counter() - started:.1f}s", flush=True)


def roberta_scores(official, valid, pool, tokenizer, classes, device, fold):
    tokens, labels = official
    results = {}
    for variant in ("official", "staged", "mixed"):
        path = OUTPUT / f"fold{fold}_roberta_{variant}.npz"
        if path.exists():
            with np.load(path) as data:
                if not np.array_equal(data["ids"], valid.id.to_numpy(dtype=str)):
                    raise ValueError(f"Cached predictions use a different fold: {path}")
                results[variant] = data["scores"]
            continue
        model = new_roberta(classes, device)
        if variant == "mixed":
            train_stage(model, tokenizer, *mix_encodings(official, pool), device, f"fold {fold} mixed")
        elif variant == "staged":
            checkpoint = OUTPUT / "public_warm_start.pt"
            if not checkpoint.exists():
                pool_tokens, pool_labels = pool
                train_stage(model, tokenizer, pool_tokens, pool_labels, np.ones(len(pool_labels)), device, "public warm start")
                # The public stage is shared across folds. Only save tensors that were updated.
                state = {name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}
                torch.save(state, checkpoint.with_suffix(".tmp"))
                checkpoint.with_suffix(".tmp").replace(checkpoint)
            trainable_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        param.copy_(trainable_state[name])
            train_stage(model, tokenizer, tokens, labels, np.ones(len(labels)), device, f"fold {fold} staged", lr_scale=0.5)
        else:
            train_stage(model, tokenizer, tokens, labels, np.ones(len(labels)), device, f"fold {fold} official")
        scores = predict_roberta(model.eval(), tokenizer, valid.text.tolist(), device)
        save_scores(path, ids=valid.id.to_numpy(dtype=str), scores=scores)
        results[variant] = scores
        print(f"fold {fold} RoBERTa {variant}: {balanced_accuracy_score(valid.model, classes[scores.argmax(1)]):.4f}", flush=True)
    return results


def save_scores(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def blend(svc, roberta, weight):
    return weight * standardize_rows(svc) + (1.0 - weight) * standardize_rows(roberta)


def report(folds, classes):
    collected = {}
    for fold, _, valid in folds:
        kept = stress_mask(valid, classes, fold)
        ids = valid.id.to_numpy(dtype=str)
        arrays = {}
        svc_path = OUTPUT / f"fold{fold}_svc.npz"
        if svc_path.exists():
            with np.load(svc_path) as data:
                if not np.array_equal(data["ids"], ids):
                    raise ValueError(f"Cached predictions use a different fold: {svc_path}")
                arrays.update({key: data[key] for key in data.files if key != "ids"})
        for variant in ("official", "staged", "mixed"):
            path = OUTPUT / f"fold{fold}_roberta_{variant}.npz"
            if path.exists():
                with np.load(path) as data:
                    if not np.array_equal(data["ids"], ids):
                        raise ValueError(f"Cached predictions use a different fold: {path}")
                    arrays[f"roberta_{variant}"] = data["scores"]
        if "svc_centered" in arrays:
            arrays["svc_hybrid"] = blend(arrays["svc_centered"], arrays["svc_raw_stats"], 0.5)
            arrays["stress_svc_hybrid"] = blend(arrays["stress_svc_centered"], arrays["svc_raw_stats"][kept], 0.5)
        for variant in ("official", "staged", "mixed"):
            key = f"roberta_{variant}"
            if key in arrays and "svc_centered" in arrays:
                for svc_key in ("svc_centered", "svc_raw", "svc_raw_stats", "svc_hybrid"):
                    score = arrays[svc_key]
                    weight = 0.65
                    arrays[f"{svc_key}+{key}"] = blend(score, arrays[key], weight)
                    stress_style = arrays.get(f"stress_{svc_key}", score[kept])
                    arrays[f"stress_{svc_key}+{key}"] = blend(stress_style, arrays[key][kept], weight)
                if variant == "mixed":
                    arrays["original_blend_rowwise"] = blend(arrays["svc_centered"], arrays[key], 0.35)
                    arrays["stress_original_blend_rowwise"] = blend(arrays["stress_svc_centered"], arrays[key][kept], 0.35)
        for svc_key in ("svc_raw", "svc_raw_stats"):
            if svc_key in arrays:
                arrays[f"stress_{svc_key}"] = arrays[svc_key][kept]
        for name, scores in arrays.items():
            target = valid.model.to_numpy()
            if name.startswith("stress_"):
                target = target[kept]
            predicted = classes[scores.argmax(axis=1)]
            collected.setdefault(name, []).append((fold, target, predicted))
    report = {}
    for name, rows in collected.items():
        per_fold = {fold: balanced_accuracy_score(target, pred) for fold, target, pred in rows}
        target = np.concatenate([target for _, target, _ in rows])
        predicted = np.concatenate([pred for _, _, pred in rows])
        report[name] = {"folds": per_fold, "mean": float(np.mean(list(per_fold.values()))),
                        "std": float(np.std(list(per_fold.values()))),
                        "recall": dict(zip(classes, recall_score(target, predicted, labels=classes, average=None)))}
    (OUTPUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, metrics in sorted(report.items()):
        print(f"{name:<49} BA {metrics['mean']:.4f}, SD {metrics['std']:.4f} ({len(metrics['folds'])} folds)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=("svc", "roberta", "report"))
    args = parser.parse_args()
    official = pd.read_csv(PROJECT.parent / "train.csv")
    classes = np.array(sorted(official.model.unique()))
    splits = GroupKFold(n_splits=5).split(official, groups=official.prompt_id)
    folds = [(i, official.iloc[fit], official.iloc[valid]) for i, (fit, valid) in enumerate(splits, start=1)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.branch == "report":
        report(folds, classes)
        return
    pool = load_pool(POOL_FILE, classes.tolist(), official)
    if args.branch == "roberta":
        torch.set_num_threads(4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
        pool_encodings = encode(tokenizer, pool, classes)
    for fold, fit, valid in folds:
        path = OUTPUT / f"fold{fold}_{args.branch}.npz"
        if path.exists():
            continue
        print(f"fold {fold}: {len(fit)} fit rows, {len(valid)} validation rows", flush=True)
        if args.branch == "svc":
            scores = svc_scores(fit, valid, pool, stress_mask(valid, classes, fold), classes)
        else:
            scores = roberta_scores(encode(tokenizer, fit, classes), valid, pool_encodings, tokenizer, classes, device, fold)
            scores = {f"roberta_{name}": value for name, value in scores.items()}
        save_scores(path, ids=valid.id.to_numpy(dtype=str), **scores)


if __name__ == "__main__":
    main()
