"""Run one fixed-configuration check on the prompt groups excluded from tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.svm import LinearSVC
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from stylometry import StylometryStack, center_features, make_group_labels
from train import SEED, grouped_split, score_predictions
from evaluate_external_ensemble import assign, row_standardize


def main():
    project = Path(__file__).resolve().parent
    official = pd.read_csv(project.parent / "train.csv")
    pool = pd.read_parquet(project / "external" / "ntl-public-in-style-pool-v1" / "pool_v1.parquet",
                           columns=["prompt_id", "model", "text"])
    lengths = pool.text.str.split().str.len()
    pool = pool[lengths.between(40, 250) & ~pool.text.str.contains("\ufffd", regex=False)]
    pool = pool[pool.model.isin(set(official.model))].drop_duplicates("text")
    pool = pool[~pool.text.isin(set(official.text))]
    pool = pool.groupby("model", group_keys=False).sample(n=900, random_state=SEED).reset_index(drop=True)
    train, _, holdout = grouped_split(official)

    stack = StylometryStack(views=("char", "word", "funcon"), classifier_kind="linearsvc", C=0.2)
    stack.fit(train.text.tolist(), train.model.tolist(), train.prompt_id.tolist(),
              auxiliary_frame=pool, auxiliary_weight=0.3, fit_classifier=False)
    row_weights = np.concatenate([np.ones(len(train), dtype=np.float32),
                                  np.full(len(pool), 0.3, dtype=np.float32)])
    stack.classifier = LinearSVC(C=0.2, max_iter=2000, class_weight="balanced", dual="auto")
    stack.classifier.fit(stack._training_features, stack._training_labels, sample_weight=row_weights)
    stack.classes_ = stack.classifier.classes_
    groups = make_group_labels(holdout.text.tolist(), k=stack.group_k, similarity_cut=stack.group_cut)
    sparse_features = center_features(stack._transform(holdout.text.tolist()), groups)
    sparse_scores = stack.classifier.decision_function(sparse_features)

    model_dir = project / "outputs" / "external_roberta_top4_best"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    neural = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    neural.to(device).eval()
    neural_scores = []
    with torch.inference_mode():
        for offset in range(0, len(holdout), 24):
            inputs = tokenizer(holdout.text.iloc[offset:offset + 24].tolist(), max_length=256,
                               truncation=True, padding=True, return_tensors="pt")
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = neural(**inputs).logits
            neural_scores.append(logits.float().cpu().numpy())
    neural_scores = np.concatenate(neural_scores)

    alpha = 0.35  # Selected on the prompt-grouped validation fold only.
    combined = alpha * row_standardize(sparse_scores) + (1 - alpha) * row_standardize(neural_scores)
    predictions = assign(combined, groups, stack.classes_)
    score = score_predictions(holdout, stack.classes_[predictions], stack.classes_.tolist())
    report = {"balanced_accuracy": score, "stylometry_weight": alpha,
              "roberta_weight": 1 - alpha, "rows": len(holdout),
              "prompts": int(holdout.prompt_id.nunique()),
              "prompt_recovery_ari": float(__import__("sklearn.metrics", fromlist=["adjusted_rand_score"])
                                             .adjusted_rand_score(holdout.prompt_id, groups)),
              "seed": SEED}
    output = project / "outputs"
    (output / "external_ensemble_holdout_metrics.json").write_text(json.dumps(report, indent=2),
                                                                     encoding="utf-8")
    pd.DataFrame({"id": holdout.id, "prompt_id": holdout.prompt_id, "true": holdout.model,
                  "predicted": stack.classes_[predictions]}).to_csv(
                      output / "external_ensemble_holdout_predictions.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
