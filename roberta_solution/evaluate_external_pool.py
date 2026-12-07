"""Measure how much the public auxiliary pool helps the sparse classifier."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from stylometry import StylometryStack, make_group_labels
from train import SEED, grouped_split, score_predictions


def main():
    project = Path(__file__).resolve().parent
    official = pd.read_csv(project.parent / "train.csv")
    pool_path = project / "external" / "ntl-public-in-style-pool-v1" / "pool_v1.parquet"
    pool = pd.read_parquet(pool_path, columns=["prompt_id", "model", "text", "source"])
    words = pool["text"].str.split().str.len()
    pool = pool[words.between(40, 250)].copy()
    pool = pool[~pool["text"].str.contains("\ufffd", regex=False)]
    pool = pool[pool["model"].isin(set(official["model"]))]
    pool = pool.drop_duplicates(subset="text")
    pool = pool[~pool["text"].isin(set(official["text"]))]
    train, valid, holdout = grouped_split(official)

    # Equal per-label sampling keeps the external source mixture from setting class priors.
    per_label = 900
    sampled_pool = (pool.groupby("model", group_keys=False)
                    .sample(n=per_label, random_state=SEED)
                    .reset_index(drop=True))
    valid_groups = make_group_labels(valid["text"].tolist())
    valid_ari = adjusted_rand_score(valid["prompt_id"], valid_groups)
    print(f"pool rows={len(pool)}, sampled={len(sampled_pool)}, sources={sampled_pool.source.nunique()}, "
          f"validation prompt ARI={valid_ari:.4f}", flush=True)

    weights = (0.0, 0.01, 0.03, 0.1, 0.3)
    model = StylometryStack(views=("char", "word", "funcon"), C=4.0)
    model.fit(train["text"].tolist(), train["model"].tolist(), train["prompt_id"].tolist(),
              auxiliary_frame=sampled_pool, auxiliary_weight=weights[1])
    results = {}
    best = None
    output = project / "outputs"
    output.mkdir(exist_ok=True)
    best_predictions = None
    for weight in weights:
        model.set_auxiliary_weight(weight)
        predictions, groups, _ = model.predict(valid["text"].tolist())
        score = score_predictions(valid, predictions, model.classes_.tolist())
        results[str(weight)] = {"balanced_accuracy": score}
        print(f"auxiliary row weight={weight:g}: validation balanced accuracy={score:.4f}", flush=True)
        if best is None or score > best[0]:
            best = (score, weight)
            best_predictions = predictions.copy()
    score, best_weight = best
    print(f"best auxiliary row weight={best_weight:g}, validation balanced accuracy={score:.4f}", flush=True)
    pd.DataFrame({"id": valid["id"], "prompt_id": valid["prompt_id"], "true": valid["model"],
                  "predicted": best_predictions}).to_csv(
                      output / "external_pool_validation_predictions.csv", index=False)

    # Reuse the validation-selected settings on the previously sealed holdout.
    development = pd.concat([train, valid], ignore_index=True)
    final_model = StylometryStack(views=("char", "word", "funcon"), C=4.0)
    final_model.fit(development["text"].tolist(), development["model"].tolist(),
                    development["prompt_id"].tolist(), auxiliary_frame=sampled_pool,
                    auxiliary_weight=best_weight)
    holdout_predictions, holdout_groups, _ = final_model.predict(holdout["text"].tolist())
    holdout_score = score_predictions(holdout, holdout_predictions, final_model.classes_.tolist())
    holdout_ari = adjusted_rand_score(holdout["prompt_id"], holdout_groups)
    print(f"holdout balanced accuracy={holdout_score:.4f}, prompt ARI={holdout_ari:.4f}", flush=True)
    pd.DataFrame({"id": holdout["id"], "prompt_id": holdout["prompt_id"], "true": holdout["model"],
                  "predicted": holdout_predictions, "inferred_group": holdout_groups}).to_csv(
                      output / "external_pool_holdout_predictions.csv", index=False)
    report = {
        "pool_dataset": "prvsiyan/ntl-public-in-style-pool-v1",
        "pool_license": "CC BY-SA 4.0",
        "pool_filtered_rows": len(pool),
        "pool_sampled_rows": len(sampled_pool),
        "sample_rows_per_label": per_label,
        "baseline_without_pool": results["0.0"]["balanced_accuracy"],
        "settings": results,
        "best_weight": best_weight,
        "best_validation_balanced_accuracy": score,
        "sealed_holdout_balanced_accuracy": holdout_score,
        "sealed_holdout_prompt_recovery_ari": holdout_ari,
        "validation_prompt_recovery_ari": valid_ari,
        "seed": SEED,
    }
    (output / "external_pool_validation_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
