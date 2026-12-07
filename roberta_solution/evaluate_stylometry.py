"""Compare prompt-aware TF-IDF feature views and report grouped validation scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, classification_report

from stylometry import StylometryStack, make_group_labels
from train import SEED, grouped_split, score_predictions


def main():
    project = Path(__file__).resolve().parent
    frame = pd.read_csv(project.parent / "train.csv")
    train, valid, holdout = grouped_split(frame)
    configs = [
        (("char", "word", "funcon"), 4.0),
        (("char", "word", "funcon", "shape"), 4.0),
        (("char", "word", "funcon", "punct"), 4.0),
        (("char", "word", "funcon", "shape", "punct"), 4.0),
        (("char", "word", "funcon", "shape", "punct"), 8.0),
    ]
    inferred_groups = make_group_labels(valid["text"].tolist())
    ari = adjusted_rand_score(valid["prompt_id"], inferred_groups)
    _, counts = np.unique(inferred_groups, return_counts=True)
    print(f"Validation prompt recovery ARI={ari:.4f}, recovered groups={len(counts)}, "
          f"sizes 1-18={np.sum((counts >= 1) & (counts <= 18))}, oversized={np.sum(counts > 18)}", flush=True)
    results = {}
    best = None
    output = project / "outputs"
    output.mkdir(exist_ok=True)
    for views, C in configs:
        name = f"{'_'.join(views)}_C{C:g}"
        model = StylometryStack(views=views, C=C).fit(train["text"].tolist(), train["model"].tolist(),
                                                       train["prompt_id"].to_numpy())
        predictions, groups, scores = model.predict(valid["text"].tolist())
        accuracy = score_predictions(valid, predictions, model.classes_.tolist())
        results[name] = {"balanced_accuracy": accuracy, "groups_ari": ari}
        print(f"{name}: balanced_accuracy={accuracy:.4f}", flush=True)
        if best is None or accuracy > best[0]:
            best = (accuracy, name, predictions, groups, scores, model.classes_)
    accuracy, name, predictions, groups, scores, classes = best
    print(f"Best configuration: {name} ({accuracy:.4f})", flush=True)
    print(classification_report(valid["model"], predictions, labels=classes,
                                zero_division=0), flush=True)
    pd.DataFrame({"id": valid["id"], "prompt_id": valid["prompt_id"], "true": valid["model"],
                  "predicted": predictions, "inferred_group": groups}).to_csv(
                      output / "stylometry_validation_predictions.csv", index=False)
    np.save(output / "stylometry_validation_scores.npy", scores)
    with (output / "stylometry_validation_metrics.json").open("w", encoding="utf-8") as file:
        json.dump({"configurations": results, "best": name, "best_balanced_accuracy": accuracy,
                   "prompt_group_ari": ari, "seed": SEED}, file, indent=2)

    # Keep the 30-prompt holdout sealed until the validation-selected setting is fixed.
    final_model = StylometryStack(views=("char", "word", "funcon"), C=4.0)
    development = pd.concat([train, valid], ignore_index=True)
    final_model.fit(development["text"].tolist(), development["model"].tolist(),
                    development["prompt_id"].to_numpy())
    holdout_predictions, holdout_groups, _ = final_model.predict(holdout["text"].tolist())
    holdout_score = score_predictions(holdout, holdout_predictions, final_model.classes_.tolist())
    holdout_ari = adjusted_rand_score(holdout["prompt_id"], holdout_groups)
    print(f"Sealed holdout balanced_accuracy={holdout_score:.4f}, prompt-recovery ARI={holdout_ari:.4f}", flush=True)
    pd.DataFrame({"id": holdout["id"], "prompt_id": holdout["prompt_id"], "true": holdout["model"],
                  "predicted": holdout_predictions, "inferred_group": holdout_groups}).to_csv(
                      output / "stylometry_holdout_predictions.csv", index=False)
    with (output / "stylometry_validation_metrics.json").open("r+", encoding="utf-8") as file:
        report = json.load(file)
        report["sealed_holdout_balanced_accuracy"] = holdout_score
        report["sealed_holdout_prompt_group_ari"] = holdout_ari
        file.seek(0)
        json.dump(report, file, indent=2)
        file.truncate()


if __name__ == "__main__":
    main()
