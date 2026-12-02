from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv
import io
import json

folder = Path("track_b")
results = folder / "results"
read = lambda p: list(csv.DictReader(p.open(encoding="utf-8", newline="")))
b = read(results / "patchcore_runs.csv")
a = read(results / "supervised_runs.csv")
tuning = read(results / "patchcore_tuning.csv")
scores = read(results / "patchcore_scores.csv")
splits = read(results / "patchcore_splits.csv")
config = json.loads((results / "selected_config.json").read_text())
assert len(tuning) == 12
assert len(splits) == 9
assert len(a) == 9
assert len(b) == 45
assert {r["category"] for r in splits} == {"tile", "toothbrush", "transistor"}
assert {r["category"] for r in scores} == {"tile", "toothbrush", "transistor"}
assert len(scores) == sum(int(s["test_good"]) + int(s["test_defect"]) for s in splits)
assertlen = lambda runs, keys: len({tuple(r[k] for k in keys) for r in runs}) == len(runs)
assert assertlen(a, ("mode", "seed"))
assert assertlen(b, ("category", "augmentation", "seed"))
assert assertlen(scores, ("category", "image", "seed"))
for row in b:
    for k, v in config.items():
        assert str(v) == row[k]
    assert 0 <= float(row["auroc"]) <= 1
    assert 0 <= float(row["recall_at_10fpr"]) <= 1
    sp = next(r for r in splits if r["category"] == row["category"] and r["seed"] == row["seed"])
    assert int(row["tn"]) + int(row["fp"]) == int(sp["test_good"])
    assert int(row["fn"]) + int(row["tp"]) == int(sp["test_defect"])
for name in ("patchcore.py", "supervised.py", "make_pdfs.py", "make_notebook.py"):
    compile((folder / name).read_text(encoding="utf-8-sig"), name, "exec")
package = folder / "Track_B_GitHub_Package.zip"
with ZipFile(package, "w", compression=ZIP_DEFLATED) as z:
    for name in ("README.md", ".gitignore", "requirements.txt", "patchcore.py", "supervised.py",
                 "Track_B.ipynb"):
        if name == "Track_B.ipynb":
            text = (folder / name).read_text(encoding="utf-8")
            text = text.replace("C:/Users/User/Downloads/mvtec_anomaly_detection.tar", "path/to/extracted/mvtec_ad")
            z.writestr(f"track_b/{name}", text)
        else:
            z.write(folder / name, f"track_b/{name}")
    for name in ("patchcore_runs", "patchcore_scores", "patchcore_tuning", "patchcore_splits",
                 "supervised_runs", "supervised_losses"):
        filename = f"{name}.csv"
        z.write(results / filename, f"track_b/results/{filename}")
    z.write(results / "selected_config.json", "track_b/results/selected_config.json")
with ZipFile(package) as z:
    assert z.testzip() is None
    print(f"Validated {len(z.namelist())} archive entries and all experiment run counts.")
