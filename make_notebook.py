import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--dataset", default="C:/Users/User/Downloads/mvtec_anomaly_detection.tar")
settings = p.parse_args()


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


def source(name):
    text = (HERE / name).read_text(encoding="utf-8-sig")
    return code(f"%%writefile {name}\n{text.strip()}\n")


def result_table():
    import statistics as stats
    path = HERE / "results" / "patchcore_runs.csv"
    if not path.is_file():
        return ""
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["augmentation"] == "none"]
    if len(rows) != 9:
        return ""
    header = ["| Category | AUROC | Recall at 10% FPR |", "|---|---:|---:|"]
    def summary(values):
        return f"{stats.mean(values):.3f} ± {stats.stdev(values):.3f}"

    keys = ("auroc", "recall_at_10fpr")
    for cat in ("tile", "toothbrush", "transistor"):
        data = [r for r in rows if r["category"] == cat]
        auc, recall = [summary([float(r[key]) for r in data]) for key in keys]
        header.append(f"| {cat} | {auc} | {recall} |")
    auc, recall = [summary([stats.mean(float(r[key]) for r in rows if r["seed"] == seed)
                            for seed in ("0", "1", "2")]) for key in keys]
    header.append(f"| Macro average | {auc} | {recall} |")
    return "\n".join(header)


cells = [
    markdown("# Track B · Small-data defect detection\n"
             "CISE2181 midterm · MVTec AD · tile, toothbrush, transistor\n\n"
             "This notebook contains the complete Track B experiment and the supervised reference. "
             "Run it from its own folder. When you run the experiment sections, the notebook writes "
             "the two Python scripts included below. By default the experiment switches are off so you can inspect the saved results."),
    code(f"from pathlib import Path\nimport sys\nimport os\nimport subprocess\n"
         f"DATASET = Path({settings.dataset!r})\n"
         "CACHE = Path('../.torch-cache')\nRUN_PATCHCORE = False\nRUN_SUPERVISED = False\n"
         "os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')\n"
         "os.environ.setdefault('OMP_NUM_THREADS', '3')\n"),
    markdown("## Track B · PatchCore\n"
             "The fixed validation split is made from normal training images. "
             "Tuning ranks 12 settings using two proxy defect families created from validation normals. "
             "The selected configuration is evaluated on the official test split across three seeds."),
    source("patchcore.py"),
    code("if RUN_PATCHCORE:\n"
         "    subprocess.run([sys.executable, 'patchcore.py', str(DATASET),\n"
         "                    '--cache', str(CACHE)], check=True)\n"),
    markdown("## Track A · Supervised ResNet-18 reference\n"
             "Adapted from the CISE2181 Topic 10 course notebook. "
             "A separately held-out split of the transistor official test images is used for this reference."),
    source("supervised.py"),
    code("if RUN_SUPERVISED:\n"
         "    subprocess.run([sys.executable, 'supervised.py', str(DATASET),\n"
         "                    '--cache', str(CACHE)], check=True)\n"),
    markdown("## Saved results\n" + result_table()),
    code("import pandas as pd\nfrom IPython.display import display\n"
         "for name in ('patchcore_splits', 'patchcore_tuning', 'patchcore_runs', 'supervised_runs'):\n"
         "    result = Path('results') / f'{name}.csv'\n"
         "    if result.exists():\n"
         "        print(name)\n"
         "        display(pd.read_csv(result))\n"),
]
for i, cell in enumerate(cells, 1):
    cell["id"] = f"trackb-{i:02}"
document = {"cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "file_extension": ".py", "mimetype": "text/x-python"}},
            "nbformat": 4, "nbformat_minor": 5}
(HERE / "Track_B.ipynb").write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
