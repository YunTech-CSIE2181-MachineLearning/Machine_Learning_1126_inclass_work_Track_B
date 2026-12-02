import json
from pathlib import Path

root = Path.cwd()
nb = json.loads(next(root.glob("*到第9節.ipynb")).read_text(encoding="utf-8"))
sources = {i: "".join(nb["cells"][i]["source"]) for i in (4, 10, 11, 14, 16, 24, 25)}
header = """# Supervised baseline adapted from the CISE2181 Topic 10 course notebook.
import argparse
import csv
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T

from patchcore import DEVICE, runtime

parser = argparse.ArgumentParser()
parser.add_argument("dataset", type=Path)
parser.add_argument("--cache", type=Path, default=Path(".torch-cache"))
args = parser.parse_args()
runtime(args.cache)
DATA_ROOT = args.dataset
CATEGORIES = ["transistor"]
IMG_SIZE = 224
CACHE_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 30
PATIENCE = 6
SPLIT_SEED = 42
TARGET_FPR = .1
NUM_WORKERS = 0
SPLIT_DIR = Path(__file__).resolve().parent / "results"
SPLIT_DIR.mkdir(exist_ok=True)
"""
sources[4] = sources[4].split("warnings.filterwarnings")[0]
sources[10] = sources[10].replace(
    '        return pd.read_csv(csv).fillna({"mask": ""})',
    '        saved = pd.read_csv(csv).fillna({"mask": ""})\n'
    '        if Path(saved.iloc[0].path).is_relative_to(root.resolve()):\n'
    '            return saved'
).replace('str(f)', 'str(f.resolve())').replace('str(m)', 'str(m.resolve())')
sources[10] = sources[10].split("for c, df in SPLITS.items()")[0]
sources[11] = sources[11].split("def load_mask")[0]
sources[16] = sources[16].split('model, head = build_model("resnet18"')[0]
sources[24] = sources[24].replace("recall_at_5fpr=", "recall_at_10fpr=")
end = """
rows = []
histories = []
for mode in ("scratch", "frozen", "finetune"):
    for seed in (0, 1, 2):
        row, history, _, _ = run_experiment("transistor", mode=mode, seed=seed)
        rows.append(row)
        histories.append(history.assign(mode=mode, seed=seed))
        pd.DataFrame(rows).to_csv(SPLIT_DIR / "supervised_runs.csv", index=False)
        pd.concat(histories).to_csv(SPLIT_DIR / "supervised_losses.csv", index=False)
        print(row, flush=True)
"""
target = Path("track_b/supervised.py")
target.write_text(header + "\n\n".join(sources.values()) + end, encoding="utf-8")
