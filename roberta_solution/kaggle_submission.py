"""Earlier contrastive-RoBERTa submission experiment.

This is retained for comparison. The better-performing current pipeline lives in
``submission_ensemble.py`` and is built into ``name_that_llm_ensemble_submission.ipynb``.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

SEED = 42
MAX_LENGTH = 384
EPOCHS = 3
CLASSES_PER_BATCH = 6


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AuthorAttributionModel(nn.Module):
    def __init__(self, encoder, n_classes, projection_dim=128):
        super().__init__()
        self.encoder = encoder
        self.projection = nn.Linear(encoder.config.hidden_size, projection_dim)
        self.author_queries = nn.Parameter(torch.empty(n_classes, projection_dim))
        nn.init.normal_(self.author_queries, std=0.02)
        self.global_classifier = nn.Linear(projection_dim, n_classes)
        self.local_classifier = nn.Linear(projection_dim, 1, bias=False)
        self.scale = projection_dim ** -0.5

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        projected = self.projection(hidden)
        global_vector = F.normalize(projected[:, 0], dim=-1)
        token_mask = attention_mask.bool().clone()
        token_mask[:, 0] = False
        token_mask.scatter_(1, (attention_mask.sum(1) - 1).unsqueeze(1), False)
        attention_logits = torch.einsum("btd,cd->bct", projected, self.author_queries) * self.scale
        attention_logits = attention_logits.masked_fill(~token_mask[:, None, :], torch.finfo(attention_logits.dtype).min)
        weights = torch.softmax(attention_logits.float(), dim=-1).to(projected.dtype)
        local_vectors = torch.einsum("bct,btd->bcd", weights, projected)
        logits = self.global_classifier(global_vector) + self.local_classifier(local_vectors).squeeze(-1)
        return logits, global_vector


def freeze_encoder_bottom_layers(encoder):
    for parameter in encoder.parameters():
        parameter.requires_grad = False
    for layer in encoder.encoder.layer[-2:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True


def make_batches(frame, classes, epoch_seed):
    rng = random.Random(epoch_seed)
    prompt_rows = {}
    for prompt_id, part in frame.groupby("prompt_id", sort=False):
        prompt_rows[prompt_id] = {row.model: row.Index for row in part.itertuples()}
    prompt_ids = list(prompt_rows)
    rng.shuffle(prompt_ids)
    if len(prompt_ids) % 2:
        prompt_ids.append(rng.choice(prompt_ids))
    chunks = [classes[index:index + CLASSES_PER_BATCH] for index in range(0, len(classes), CLASSES_PER_BATCH)]
    batches = []
    for offset in range(0, len(prompt_ids), 2):
        first, second = (prompt_rows[prompt_ids[offset]], prompt_rows[prompt_ids[offset + 1]])
        available = [label for label in classes if label in first and label in second]
        for chunk in chunks:
            selected = [label for label in chunk if label in available]
            if not selected:
                continue
            positions = {label: i for i, label in enumerate(selected)}
            indices = [first[label] for label in selected] + [second[label] for label in selected]
            targets, candidates = [], []
            for prompt_index, prompt in enumerate((first, second)):
                for label in selected:
                    targets.append(classes.index(label))
                    anchor = prompt_index * len(selected) + positions[label]
                    positive = (1 - prompt_index) * len(selected) + positions[label]
                    negatives = [prompt_index * len(selected) + positions[other]
                                 for other in selected if other != label]
                    candidates.append([positive, *negatives])
            batches.append((indices, targets, candidates))
    rng.shuffle(batches)
    return batches


def collate(encoded, indices, pad_id, device):
    width = max(len(encoded["input_ids"][index]) for index in indices)
    input_ids = torch.full((len(indices), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(indices), width), dtype=torch.long)
    for row, index in enumerate(indices):
        sequence = encoded["input_ids"][index]
        input_ids[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[row, :len(sequence)] = 1
    return input_ids.to(device), attention_mask.to(device)


def train_model(train_frame, model_dir):
    seed_everything()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    labels = sorted(train_frame["model"].unique())
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    encoder = AutoModel.from_pretrained(model_dir, local_files_only=True)
    freeze_encoder_bottom_layers(encoder)
    model = AuthorAttributionModel(encoder, len(labels)).to(device)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": 2e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")], "lr": 3e-4},
    ], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    encoded = tokenizer(train_frame["text"].tolist(), max_length=MAX_LENGTH, truncation=True, padding=False)
    for epoch in range(EPOCHS):
        model.train()
        model.encoder.embeddings.eval()
        for layer in model.encoder.encoder.layer[:-2]:
            layer.eval()
        if model.encoder.pooler is not None:
            model.encoder.pooler.eval()
        batches = make_batches(train_frame, labels, SEED + epoch)
        for step, (indices, targets, candidate_indices) in enumerate(batches, start=1):
            input_ids, attention_mask = collate(encoded, indices, tokenizer.pad_token_id, device)
            anchors = torch.arange(len(targets), device=device)
            target_tensor = torch.tensor(targets, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits, vectors = model(input_ids, attention_mask)
                classification_loss = F.cross_entropy(logits[anchors], target_tensor)
                contrastive = torch.stack([
                    (vectors[anchor].unsqueeze(0) @ vectors[candidates].T).squeeze(0) / 0.1
                    for anchor, candidates in zip(anchors.tolist(), candidate_indices)
                ])
                contrastive_loss = F.cross_entropy(contrastive, torch.zeros(len(targets), dtype=torch.long, device=device))
                loss = classification_loss + 0.15 * contrastive_loss
            if device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
            if step % 25 == 0 or step == len(batches):
                print(f"epoch {epoch + 1}/{EPOCHS}, batch {step}/{len(batches)}, loss {loss.item():.4f}")
    return model, tokenizer, labels, device


@torch.inference_mode()
def predict(model, tokenizer, labels, device, texts):
    model.eval()
    output = []
    for start in range(0, len(texts), 12):
        batch = tokenizer(texts[start:start + 12], max_length=MAX_LENGTH, truncation=True,
                          padding=True, return_tensors="pt")
        batch = {key: value.to(device) for key, value in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits, _ = model(**batch)
        output.extend(np.asarray(labels)[logits.float().argmax(dim=-1).cpu().numpy()].tolist())
    return output


def main():
    train_path = Path("/kaggle/input/competitions/name-that-llm/train.csv")
    test_path = Path("/kaggle/input/competitions/name-that-llm/test.csv")
    model_dir = Path(os.environ.get("MODEL_DIR", "/kaggle/input/roberta-base"))
    train_frame = pd.read_csv(train_path)
    test_frame = pd.read_csv(test_path)
    model, tokenizer, labels, device = train_model(train_frame, model_dir)
    predictions = predict(model, tokenizer, labels, device, test_frame["text"].tolist())
    submission = pd.DataFrame({"id": test_frame["id"], "model": predictions})
    submission.to_parquet("/kaggle/working/submission.parquet", index=False)
    assert submission["id"].is_unique and submission["model"].notna().all()
    assert set(submission["model"]).issubset(set(labels))
    print(f"Wrote {len(submission)} predictions to /kaggle/working/submission.parquet")


if __name__ == "__main__":
    main()
