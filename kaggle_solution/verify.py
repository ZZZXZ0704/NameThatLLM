"""Offline consistency checks. No training, network calls or competition files needed."""

import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "records"


def table(name):
    with (RECORDS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_code(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4, path
    blocks = []
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell["execution_count"] is None and not cell["outputs"], (path, i)
        code = "".join(cell["source"])
        compile(code, f"{path.name} cell {i}", "exec")
        blocks.append(code)
    assert blocks, path
    return blocks


def original_digest(blocks):
    # 去掉归档时新加的中文注释，按原代码单元顺序重建摘要。
    sources = ["".join(line for line in code.splitlines(keepends=True)
                       if not line.startswith("# 团队注释｜")) for code in blocks]
    data = json.dumps(sources, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def check_links():
    for doc in [ROOT.parent / "README.md", *ROOT.rglob("*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", doc.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            name, _, anchor = link.partition("#")
            target = (doc.parent / name).resolve()
            assert ROOT.parent in target.parents and target.is_file(), (doc, link)
            if anchor.startswith("L"):
                start, end = re.fullmatch(r"L(\d+)(?:-L(\d+))?", anchor).groups()
                size = len(target.read_text(encoding="utf-8").splitlines())
                assert 1 <= int(start) <= int(end or start) <= size, (doc, link)


def main():
    runs = table("notebooks.csv")
    inputs = json.loads((RECORDS / "inputs.json").read_text(encoding="utf-8"))
    expected = {ROOT / r["code"] for r in runs}
    assert len(runs) == len(inputs) == len(expected)
    assert expected == set(ROOT.glob("*/*.ipynb"))
    for run in runs:
        key = run["kaggle_ref"] + "/v" + run["version"]
        assert inputs[key]["code"] == run["code"], key
        code = read_code(ROOT / run["code"])
        assert original_digest(code) == run["original_code_sha256"], key
        if run["code"].startswith("v36/"):
            view = (ROOT / "v36/model.py").read_text(encoding="utf-8")
            compile(view, "v36/model.py", "exec")
            assert [s.rstrip() for s in view.split("\n# %%\n")[1:]] == [s.rstrip() for s in code]

    submissions = table("submissions.csv")
    by_id = {r["submission"]: r for r in submissions}
    assert len(by_id) == len(submissions)
    rows = [r for r in runs if r["submission"]]
    assert {r["submission"] for r in rows} == {
        s["submission"] for s in submissions if s["reference_type"] == "snapshot"}
    for r in rows:
        s = by_id[r["submission"]]
        assert all(r[k] == s[k] for k in ("kaggle_ref", "version", "code", "public_score")), r
    for s in submissions:
        assert (ROOT / s["code"]).is_file(), s
        assert s["score_status"] == ("SCORED" if s["public_score"] else "RERUN_ERROR"), s
    splits = [s for s in table("offline/splits.csv") if s["split"] != "topic"]
    assert len(splits) == 12
    for row in table("offline/comparisons.csv"):
        if row["group"] == "all12":
            actual = mean(float(s[row["variant"]]) for s in splits)
            assert abs(actual - float(row["mean_pct"])) < 1e-7, row
    check_links()
    print(f"通过校验，共 {len(runs)} 份 Notebook、{len(submissions)} 次提交记录和 {len(splits)} 轮常规验证。")


if __name__ == "__main__":
    main()
