"""Run the lightweight SVC-only Kaggle pipeline locally or in a Notebook."""

from pathlib import Path
import time
import os

import pandas as pd

from stylometry import StylometryStack


def locate_competition_data():
    input_root = Path("/kaggle/input")
    known = [
        input_root / "competitions" / "name-that-llm",
        input_root / "name-that-llm",
    ]
    for path in known:
        if (path / "train.csv").is_file() and (path / "test.csv").is_file():
            return path
    for train_path in input_root.rglob("train.csv"):
        if (train_path.parent / "test.csv").is_file():
            return train_path.parent
    raise FileNotFoundError("Could not locate competition train.csv and test.csv under /kaggle/input")


def main():
    started = time.perf_counter()
    data_dir = Path(os.environ["COMPETITION_DATA_DIR"]) if "COMPETITION_DATA_DIR" in os.environ else locate_competition_data()
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    model = StylometryStack(views=("char", "word", "funcon"), C=4.0)
    model.fit(train["text"].tolist(), train["model"].tolist(), train["prompt_id"].to_numpy())
    predictions, test_groups, _ = model.predict(test["text"].tolist())
    submission = pd.DataFrame({"id": test["id"], "model": predictions})
    assert submission["id"].notna().all() and submission["id"].is_unique
    assert submission["model"].notna().all()
    assert set(submission["model"]).issubset(set(model.classes_))
    output = Path(os.environ.get("SUBMISSION_PATH", "/kaggle/working/submission.parquet"))
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output, index=False)
    group_sizes = pd.Series(test_groups).value_counts()
    print(f"Predicted {len(submission)} rows, recovered {len(group_sizes)} prompt groups "
          f"(largest group {group_sizes.max()}), elapsed {time.perf_counter() - started:.1f}s")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
