"""Compare linear classifiers on one shared external-pool feature matrix."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC

from stylometry import StylometryStack, make_group_labels
from train import SEED, grouped_split, score_predictions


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
    train, valid, _ = grouped_split(official)

    # Build one shared sparse feature matrix, then compare supervised estimators on identical inputs.
    model = StylometryStack(views=("char", "word", "funcon"), classifier_kind="linearsvc", C=0.2)
    model.fit(train.text.tolist(), train.model.tolist(), train.prompt_id.tolist(),
              auxiliary_frame=pool, auxiliary_weight=0.1, fit_classifier=False)
    features, labels = model._training_features, model._training_labels
    print(f"features ready: {features.shape}, nnz={features.nnz}", flush=True)
    group_ids = make_group_labels(valid.text.tolist())
    candidates = [
        ("svc_C005_w03", LinearSVC(C=0.05, max_iter=2000, class_weight="balanced", dual="auto"), 0.3),
        ("svc_C02_w03", LinearSVC(C=0.2, max_iter=2000, class_weight="balanced", dual="auto"), 0.3),
        ("svc_C1_w03", LinearSVC(C=1.0, max_iter=2000, class_weight="balanced", dual="auto"), 0.3),
        ("svc_C02_w01", LinearSVC(C=0.2, max_iter=2000, class_weight="balanced", dual="auto"), 0.1),
        ("ridge_a1_w03", RidgeClassifier(alpha=1.0, class_weight="balanced"), 0.3),
    ]
    results = {}
    best = None
    output = project / "outputs"
    for name, classifier, pool_weight in candidates:
        weights = [1.0] * len(train) + [pool_weight] * len(pool)
        classifier.fit(features, labels, sample_weight=weights)
        model.classifier = classifier
        model.classes_ = classifier.classes_
        predictions, _, _ = model.predict(valid.text.tolist())
        score = score_predictions(valid, predictions, model.classes_.tolist())
        results[name] = score
        print(f"{name}: {score:.4f}", flush=True)
        if best is None or score > best[0]:
            best = (score, name, predictions)
    score, name, predictions = best
    report = {"pool_dataset": "prvsiyan/ntl-public-in-style-pool-v1", "best": name,
              "best_validation_balanced_accuracy": score, "candidates": results,
              "validation_prompt_recovery_ari": float(__import__("sklearn.metrics", fromlist=["adjusted_rand_score"])
                                                       .adjusted_rand_score(valid.prompt_id, group_ids)),
              "sampled_pool_rows": len(pool), "seed": SEED}
    (output / "external_solver_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame({"id": valid.id, "prompt_id": valid.prompt_id, "true": valid.model,
                  "predicted": predictions}).to_csv(output / "external_solver_predictions.csv", index=False)


if __name__ == "__main__":
    main()
