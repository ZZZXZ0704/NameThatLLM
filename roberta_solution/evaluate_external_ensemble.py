"""Choose a score blend on validation; never use the final check fold for tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

from stylometry import StylometryStack, center_features, make_group_labels
from train import SEED, grouped_split, score_predictions


def assign(scores, groups, classes):
    """Map row scores to class IDs, with one-to-one assignment per inferred group."""
    from scipy.optimize import linear_sum_assignment

    predictions = scores.argmax(axis=1)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups == group)
        if 1 < len(rows) <= len(classes):
            rr, cc = linear_sum_assignment(-scores[rows])
            predictions[rows[rr]] = cc
    return predictions


def row_standardize(scores):
    """Center and scale each row before combining unlike model score types."""
    centered = scores - scores.mean(axis=1, keepdims=True)
    return centered / (scores.std(axis=1, keepdims=True) + 1e-6)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("top4", "fullft"), default="top4")
    args = parser.parse_args(argv)
    experiment = args.variant
    project = Path(__file__).resolve().parent
    official = pd.read_csv(project.parent / "train.csv")
    pool = pd.read_parquet(project / "external" / "ntl-public-in-style-pool-v1" / "pool_v1.parquet",
                           columns=["prompt_id", "model", "text"])
    lengths = pool.text.str.split().str.len()
    pool = pool[lengths.between(40, 250) & ~pool.text.str.contains("\ufffd", regex=False)]
    pool = pool[pool.model.isin(set(official.model))].drop_duplicates("text")
    pool = pool[~pool.text.isin(set(official.text))]
    pool = pool.groupby("model", group_keys=False).sample(n=900, random_state=SEED).reset_index(drop=True)
    train, valid, _ = grouped_split(official)

    model = StylometryStack(views=("char", "word", "funcon"), classifier_kind="linearsvc", C=0.2)
    model.fit(train.text.tolist(), train.model.tolist(), train.prompt_id.tolist(),
              auxiliary_frame=pool, auxiliary_weight=0.3, fit_classifier=False)
    labels = model._training_labels
    weights = np.concatenate([np.ones(len(train), dtype=np.float32),
                              np.full(len(pool), 0.3, dtype=np.float32)])
    model.classifier = LinearSVC(C=0.2, max_iter=2000, class_weight="balanced", dual="auto")
    model.classifier.fit(model._training_features, labels, sample_weight=weights)
    model.classes_ = model.classifier.classes_

    groups = make_group_labels(valid.text.tolist(), k=model.group_k, similarity_cut=model.group_cut)
    validation_features = center_features(model._transform(valid.text.tolist()), groups)
    sparse_scores = model.classifier.decision_function(validation_features)
    transformer_scores = np.load(project / "outputs" / f"external_roberta_{experiment}_validation_logits.npy")
    if len(transformer_scores) != len(valid) or len(model.classes_) != transformer_scores.shape[1]:
        raise ValueError("The transformer scores do not align with this validation split.")

    a, b = row_standardize(sparse_scores), row_standardize(transformer_scores)
    curves = {}
    best = (-1.0, None, None)
    for alpha in np.linspace(0, 1, 21):
        combined = alpha * a + (1.0 - alpha) * b
        pred_ids = assign(combined, groups, model.classes_)
        score = score_predictions(valid, model.classes_[pred_ids], model.classes_.tolist())
        curves[f"{alpha:.2f}"] = score
        if score > best[0]:
            best = (score, float(alpha), pred_ids)

    report = {"validation_balanced_accuracy_by_stylometry_weight": curves,
              "best_validation_balanced_accuracy": best[0],
              "best_stylometry_weight": best[1],
              "stylometry_only_balanced_accuracy": curves["1.00"],
              "roberta_only_balanced_accuracy": curves["0.00"],
              "validation_prompt_recovery_ari": float(__import__("sklearn.metrics", fromlist=["adjusted_rand_score"])
                                                       .adjusted_rand_score(valid.prompt_id, groups)),
              "seed": SEED}
    output = project / "outputs"
    (output / f"external_ensemble_{experiment}_metrics.json").write_text(json.dumps(report, indent=2),
                                                                             encoding="utf-8")
    pd.DataFrame({"id": valid.id, "prompt_id": valid.prompt_id, "true": valid.model,
                  "predicted": model.classes_[best[2]]}).to_csv(
                      output / f"external_ensemble_{experiment}_validation_predictions.csv", index=False)
    np.save(output / f"external_ensemble_{experiment}_stylometry_scores.npy", sparse_scores)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
