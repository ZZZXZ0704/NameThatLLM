"""Run the staged RoBERTa and centered LinearSVC scoring trial offline."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.svm import LinearSVC
from transformers import AutoTokenizer

from evaluate_rowwise import blend, encode, new_roberta, train_stage
from stylometry import StylometryStack, center_features, make_group_labels
from submission_ensemble import (
    POOL_WEIGHT_FOR_SVC, SEED, load_pool, locate_base_model, locate_competition_data,
    locate_pool_file, predict_roberta,
)


ROW_WISE_SVC_WEIGHT = 0.65
EXPECTED_POOL_SHA256 = "4ae4f9b5ead5af3471e6f1e103e1b3add2af170d924a83d2c74ac7a8646489dc"
EXPECTED_BASE_SHA256 = "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81"


def require_sha256(path: Path, expected: str):
    """Pin the input contents even if Kaggle resolves a source to a new version."""
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")


def score_centered_svc(train, test, pool, classes):
    model = StylometryStack(views=("char", "word", "funcon"), C=0.2, classifier_kind="linearsvc")
    model.fit(train.text.tolist(), train.model.tolist(), train.prompt_id.tolist(), auxiliary_frame=pool,
              auxiliary_weight=POOL_WEIGHT_FOR_SVC, fit_classifier=False)
    classifier = LinearSVC(C=0.2, max_iter=3000, class_weight="balanced", dual="auto", random_state=SEED)
    weights = np.r_[np.ones(len(train)), np.full(len(pool), POOL_WEIGHT_FOR_SVC)]
    classifier.fit(model._training_features, model._training_labels, sample_weight=weights)
    model.release_training_features()
    if list(classifier.classes_) != classes:
        raise ValueError("LinearSVC class columns differ from the 18 official labels.")
    texts = test.text.tolist()
    groups = make_group_labels(texts, k=model.group_k, similarity_cut=model.group_cut)
    return classifier.decision_function(center_features(model._transform(texts), groups))


def score_staged_roberta(train, test, pool, classes, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if Path("/kaggle/working").is_dir() and device.type != "cuda":
        raise RuntimeError("Attach a GPU accelerator for this Kaggle scoring trial.")
    torch.set_num_threads(4)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = new_roberta(classes, device, base_model_path=model_path)
    # Match the staged validation recipe, including the separate optimizer and schedule.
    tokens, labels = encode(tokenizer, pool, classes)
    train_stage(model, tokenizer, tokens, labels, np.ones(len(labels)), device, "public stage")
    tokens, labels = encode(tokenizer, train, classes)
    train_stage(model, tokenizer, tokens, labels, np.ones(len(labels)), device, "official stage", lr_scale=0.5)
    return predict_roberta(model.eval(), tokenizer, test.text.tolist(), device)


def main():
    started = time.perf_counter()
    data_dir = locate_competition_data()
    train, test = (pd.read_csv(data_dir / name, dtype={"id": str}) for name in ("train.csv", "test.csv"))
    classes = sorted(train.model.unique().tolist())
    if len(classes) != 18 or test.empty or test.id.isna().any() or not test.id.is_unique:
        raise ValueError("Expected the 18 official classes and nonempty test data with unique IDs.")
    pool_path, model_path = locate_pool_file(), locate_base_model()
    require_sha256(pool_path, EXPECTED_POOL_SHA256)
    require_sha256(model_path / "model.safetensors", EXPECTED_BASE_SHA256)
    pool = load_pool(pool_path, classes, train)
    print(f"Official rows={len(train)}, public rows={len(pool)}, test rows={len(test)}", flush=True)
    style_scores = score_centered_svc(train, test, pool, classes)
    neural_scores = score_staged_roberta(train, test, pool, classes, model_path)
    if any(scores.shape != (len(test), len(classes)) or not np.isfinite(scores).all()
           for scores in (style_scores, neural_scores)):
        raise ValueError("Predictors must both return finite scores for every test row and label.")
    scores = blend(style_scores, neural_scores, ROW_WISE_SVC_WEIGHT)
    predicted = np.asarray(classes)[scores.argmax(axis=1)]
    output = (Path("/kaggle/working/submission.parquet") if Path("/kaggle/working").is_dir()
              else Path(os.environ.get("SUBMISSION_PATH", "outputs/submission_rowwise_smoke.parquet")))
    output.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({"id": test.id, "model": predicted})
    result.to_parquet(output, index=False)
    print(f"Saved {output}, rows={len(result)}, elapsed={time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
