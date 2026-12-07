"""Original RoBERTa contrastive experiment and grouped validation utilities.

The current submission recipe is implemented in ``submission_ensemble.py``;
this module remains useful for baselines and the shared fixed data split.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer


SEED = 42
MODEL_ID = "FacebookAI/roberta-base"
CLASSES_PER_BATCH = 6


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def grouped_split(frame: pd.DataFrame, seed: int = SEED):
    """Create deterministic 90/30/30 prompt-disjoint fit/validation/check splits.

    Splitting whole prompts prevents near-identical responses to one question
    from appearing on both sides of the evaluation boundary.
    """
    groups = frame["prompt_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    train_groups, valid_groups, holdout_groups = groups[:90], groups[90:120], groups[120:150]
    group_col = frame["prompt_id"]
    return tuple(
        frame[group_col.isin(selected)].reset_index(drop=True)
        for selected in (train_groups, valid_groups, holdout_groups)
    )


def score_predictions(frame: pd.DataFrame, predictions: np.ndarray, labels: list[str]) -> float:
    """Return the competition metric: unweighted mean recall over all labels."""
    matrix = confusion_matrix(frame["model"], predictions, labels=labels)
    support = matrix.sum(axis=1)
    recalls = np.divide(matrix.diagonal(), support, out=np.zeros(len(labels), dtype=float), where=support > 0)
    return float(recalls.mean())


def train_baseline(train: pd.DataFrame, valid: pd.DataFrame, labels: list[str], output: Path) -> float:
    """Compare compact TF-IDF baselines on a fixed prompt-disjoint validation set."""
    feature_sets = {
        "word_char": [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=150_000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=250_000,
                                     sublinear_tf=True)),
        ],
        "word_charwb": [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=150_000, sublinear_tf=True)),
            ("charwb", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 6), min_df=2, max_features=250_000,
                                        sublinear_tf=True)),
        ],
        "charwb": [
            ("charwb", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=2, max_features=300_000,
                                        sublinear_tf=True)),
        ],
    }
    variants = {
        "logistic_c2": LogisticRegression(C=2.0, max_iter=1500, class_weight="balanced"),
        "linear_svc_c05": LinearSVC(C=0.5, class_weight="balanced"),
        "linear_svc_c2": LinearSVC(C=2.0, class_weight="balanced"),
    }
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    best_pipeline, best_predictions, best_score = None, None, -1.0
    for feature_name, components in feature_sets.items():
        for classifier_name, classifier in variants.items():
            name = f"{feature_name}_{classifier_name}"
            model = Pipeline([("features", FeatureUnion(deepcopy(components))), ("classifier", classifier)])
            model.fit(train["text"], train["model"])
            predictions = model.predict(valid["text"])
            score = score_predictions(valid, predictions, labels)
            results[name] = score
            print(f"TF-IDF {name} validation balanced accuracy: {score:.4f}", flush=True)
            if score > best_score:
                best_pipeline, best_predictions, best_score = model, predictions, score
    best_name = max(results, key=results.get)
    best_predictions = best_pipeline.predict(valid["text"])
    print(classification_report(valid["model"], best_predictions, labels=labels, zero_division=0), flush=True)
    pd.DataFrame({"id": valid["id"], "prompt_id": valid["prompt_id"], "true": valid["model"],
                  "predicted": best_predictions}).to_csv(output / "baseline_validation_predictions.csv", index=False)
    with (output / "baseline_validation.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    return results[best_name]


class AuthorAttributionModel(nn.Module):
    def __init__(self, encoder: nn.Module, n_classes: int, projection_dim: int = 128):
        super().__init__()
        self.encoder = encoder
        hidden_size = encoder.config.hidden_size
        self.projection = nn.Linear(hidden_size, projection_dim)
        self.author_queries = nn.Parameter(torch.empty(n_classes, projection_dim))
        nn.init.normal_(self.author_queries, mean=0.0, std=0.02)
        self.global_classifier = nn.Linear(projection_dim, n_classes)
        self.local_classifier = nn.Linear(projection_dim, 1, bias=False)
        self.scale = projection_dim**-0.5

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        projected = self.projection(hidden)
        global_vector = F.normalize(projected[:, 0], dim=-1)

        token_mask = attention_mask.bool().clone()
        token_mask[:, 0] = False
        token_mask.scatter_(1, (attention_mask.sum(1) - 1).unsqueeze(1), False)
        attention_logits = torch.einsum("btd,cd->bct", projected, self.author_queries) * self.scale
        attention_logits = attention_logits.masked_fill(~token_mask[:, None, :], torch.finfo(attention_logits.dtype).min)
        attention_weights = torch.softmax(attention_logits.float(), dim=-1).to(projected.dtype)
        local_vectors = torch.einsum("bct,btd->bcd", attention_weights, projected)
        logits = self.global_classifier(global_vector) + self.local_classifier(local_vectors).squeeze(-1)
        return logits, global_vector


def freeze_encoder_bottom_layers(encoder: nn.Module) -> None:
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    for layer in encoder.encoder.layer[-2:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
    for parameter in encoder.pooler.parameters():
        parameter.requires_grad = False


def tokenized(texts: list[str], tokenizer, max_length: int) -> dict[str, list[list[int]]]:
    return tokenizer(texts, max_length=max_length, truncation=True, padding=False, add_special_tokens=True)


def make_batches(frame: pd.DataFrame, label_encoder: LabelEncoder, seed: int):
    """Build 12-row batches with cross-prompt positives and same-prompt negatives."""
    rng = random.Random(seed)
    prompt_rows = {}
    for prompt_id, part in frame.groupby("prompt_id", sort=False):
        prompt_rows[prompt_id] = {row.model: row.Index for row in part.itertuples()}

    prompt_ids = list(prompt_rows)
    rng.shuffle(prompt_ids)
    if len(prompt_ids) % 2:
        prompt_ids.append(rng.choice(prompt_ids))
    authors = list(label_encoder.classes_)
    author_chunks = [authors[i:i + CLASSES_PER_BATCH] for i in range(0, len(authors), CLASSES_PER_BATCH)]
    batches = []
    for offset in range(0, len(prompt_ids), 2):
        first_id, second_id = prompt_ids[offset:offset + 2]
        first, second = prompt_rows[first_id], prompt_rows[second_id]
        available = [author for author in authors if author in first and author in second]
        for chunk in author_chunks:
            selected = [author for author in chunk if author in available]
            if not selected:
                continue
            indices = [first[author] for author in selected] + [second[author] for author in selected]
            targets, anchors, candidates = [], list(range(len(indices))), []
            author_position = {author: position for position, author in enumerate(selected)}
            for prompt_index, prompt in enumerate((first, second)):
                for author in selected:
                    targets.append(int(label_encoder.transform([author])[0]))
                    anchor_index = prompt_index * len(selected) + author_position[author]
                    positive_index = (1 - prompt_index) * len(selected) + author_position[author]
                    negative_indices = [prompt_index * len(selected) + author_position[other]
                                        for other in selected if other != author]
                    candidates.append([positive_index, *negative_indices])
            batches.append((indices, targets, anchors, candidates))
    rng.shuffle(batches)
    return batches


def pack_batch(encoded, batch, device):
    indices, targets, anchors, candidates = batch
    lengths = [len(encoded["input_ids"][i]) for i in indices]
    width = max(lengths)
    input_ids = torch.full((len(indices), width), 1, dtype=torch.long)
    attention_mask = torch.zeros((len(indices), width), dtype=torch.long)
    for row, source_index in enumerate(indices):
        seq = encoded["input_ids"][source_index]
        input_ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[row, :len(seq)] = 1
    return (input_ids.to(device), attention_mask.to(device), torch.tensor(targets, device=device),
            torch.tensor(anchors, device=device), candidates)


def train_epoch(model, encoded, train_frame, label_encoder, optimizer, scaler, device, max_length, epoch, seed):
    model.train()
    model.encoder.embeddings.eval()
    for layer in model.encoder.encoder.layer[:-2]:
        layer.eval()
    if model.encoder.pooler is not None:
        model.encoder.pooler.eval()
    batches = make_batches(train_frame, label_encoder, seed + epoch)
    total_loss, total_cls, total_con = 0.0, 0.0, 0.0
    use_amp = device.type == "cuda"
    for step, batch in enumerate(batches, start=1):
        input_ids, attention_mask, targets, anchors, candidates = pack_batch(encoded, batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits, vectors = model(input_ids, attention_mask)
            classification_loss = F.cross_entropy(logits[anchors], targets)
            vector_anchors = vectors[anchors]
            candidate_scores = []
            for anchor_index, candidate_indices in zip(anchors.tolist(), candidates):
                candidate_vectors = vectors[candidate_indices]
                candidate_scores.append((vectors[anchor_index].unsqueeze(0) @ candidate_vectors.T).squeeze(0) / 0.1)
            contrastive_logits = torch.stack(candidate_scores)
            contrastive_loss = F.cross_entropy(contrastive_logits, torch.zeros(len(candidates), dtype=torch.long, device=device))
            loss = classification_loss + 0.15 * contrastive_loss
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
        total_loss += loss.item()
        total_cls += classification_loss.item()
        total_con += contrastive_loss.item()
        if step % 10 == 0 or step == len(batches):
            print(f"epoch={epoch + 1} step={step}/{len(batches)} loss={loss.item():.4f}", flush=True)
    return {"loss": total_loss / len(batches), "classification_loss": total_cls / len(batches),
            "contrastive_loss": total_con / len(batches)}


@torch.inference_mode()
def predict(model, texts, tokenizer, device, max_length, batch_size=12):
    model.eval()
    predictions, probabilities = [], []
    for offset in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[offset:offset + batch_size], max_length=max_length, truncation=True,
                            padding=True, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _ = model(**encoded)
        probs = torch.softmax(logits.float(), dim=-1)
        probabilities.extend(probs.cpu().numpy())
        predictions.extend(probs.argmax(-1).cpu().numpy())
    return np.asarray(predictions), np.asarray(probabilities)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(".."))
    parser.add_argument("--model-dir", type=Path, default=Path("models/roberta-base"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    seed_everything()
    here = Path(__file__).resolve().parent
    data_dir = args.data_dir.resolve()
    model_dir = (here / args.model_dir).resolve() if not args.model_dir.is_absolute() else args.model_dir
    output = (here / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    train_frame = pd.read_csv(data_dir / "train.csv")
    train, valid, holdout = grouped_split(train_frame)
    print(f"split rows={len(train)}/{len(valid)}/{len(holdout)}, prompts="
          f"{train.prompt_id.nunique()}/{valid.prompt_id.nunique()}/{holdout.prompt_id.nunique()}", flush=True)
    labels = sorted(train_frame["model"].unique())
    if not args.skip_baseline:
        train_baseline(train, valid, labels, output)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    encoder = AutoModel.from_pretrained(str(model_dir), local_files_only=True)
    freeze_encoder_bottom_layers(encoder)
    label_encoder = LabelEncoder().fit(labels)
    model = AuthorAttributionModel(encoder, len(labels)).to(device)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    print(f"trainable parameters={trainable:,}", flush=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 2e-5},
        {"params": [p for name, p in model.named_parameters() if not name.startswith("encoder.")], "lr": 3e-4},
    ], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train_encoded = tokenized(train["text"].tolist(), tokenizer, args.max_length)
    valid_encoded = tokenized(valid["text"].tolist(), tokenizer, args.max_length)
    best_score, best_state, history = -1.0, None, []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        metrics = train_epoch(model, train_encoded, train, label_encoder, optimizer, scaler, device,
                              args.max_length, epoch, SEED)
        predictions, _ = predict(model, valid["text"].tolist(), tokenizer, device, args.max_length)
        predicted_labels = label_encoder.inverse_transform(predictions)
        score = score_predictions(valid, predicted_labels, labels)
        metrics["validation_balanced_accuracy"] = score
        history.append(metrics)
        print(f"epoch={epoch + 1} train_loss={metrics['loss']:.4f} val_balanced_accuracy={score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    valid_predictions, valid_probabilities = predict(model, valid["text"].tolist(), tokenizer, device, args.max_length)
    valid_labels = label_encoder.inverse_transform(valid_predictions)
    print(f"Best validation balanced accuracy: {best_score:.4f}", flush=True)
    print(classification_report(valid["model"], valid_labels, labels=labels, zero_division=0), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": valid["id"], "prompt_id": valid["prompt_id"], "true": valid["model"],
                  "predicted": valid_labels}).to_csv(output / "validation_predictions.csv", index=False)
    np.save(output / "validation_probabilities.npy", valid_probabilities)
    with (output / "training_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump({"seed": SEED, "split_prompts": {"train": train.prompt_id.unique().tolist(),
                 "valid": valid.prompt_id.unique().tolist(), "holdout": holdout.prompt_id.unique().tolist()},
                 "best_validation_balanced_accuracy": best_score, "epochs": history,
                 "elapsed_seconds": time.perf_counter() - started, "max_length": args.max_length}, handle, indent=2)
    torch.save({"state_dict": model.state_dict(), "labels": labels, "max_length": args.max_length},
               output / "best_validation_model.pt")
    print(f"elapsed={time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
