from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance, ImageOps
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from torch.nn import functional as nnf

CATEGORIES = ("tile", "toothbrush", "transistor")
SEEDS = (0, 1, 2)
AUGS = ("none", "flip", "rotate", "jitter", "blur")
BASE = ("resnet18", "mid+deep", 224, .02)
RESULTS = Path(__file__).resolve().parent / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CACHE = {}


def save_csv(name, rows):
    with (RESULTS / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paths(root, category, seed):
    folder = root / category
    normal = sorted((folder / "train/good").glob("*.png"))
    train, val = np.split(np.random.default_rng(seed).permutation(len(normal)),
                          [int(len(normal) * .8)])
    return [normal[i] for i in train], [normal[i] for i in val], sorted(
        (folder / "test").glob("*/*.png"))


def model_for(backbone):
    if backbone in MODEL_CACHE:
        return MODEL_CACHE[backbone]
    MODEL_CACHE.clear()
    model = getattr(models, backbone)(weights="DEFAULT").to(DEVICE).eval()
    if backbone == "resnet18":
        layers = [model.layer1, model.layer2, model.layer3]
    elif backbone == "mobilenet_v3_large":
        layers = [model.features[i] for i in (3, 6, 12)]
    else:
        layers = [model.features[i] for i in (2, 3, 5)]
    captured = {}
    for name, layer in zip(("early", "mid", "deep"), layers):
        layer.register_forward_hook(lambda _, args, out, key=name: captured.update({key: out}))
    MODEL_CACHE[backbone] = model, captured
    return model, captured


def transform_image(path, size, variant):
    with Image.open(path) as original:
        img = original.resize((size, size), Image.Resampling.BILINEAR).convert("RGB")
    if variant == "flip":
        img = ImageOps.mirror(img)
    elif variant == "rotate":
        img = img.rotate(90)
    elif variant == "jitter":
        img = ImageEnhance.Brightness(img).enhance(1.25)
    elif variant == "blur":
        img = img.filter(ImageFilter.GaussianBlur(1.3))
    elif variant in ("proxy_line", "proxy_spot"):
        rng = np.random.default_rng(int(path.stem) + (10000 if variant == "proxy_spot" else 0))
        x, y = rng.integers(size // 5, size * 4 // 5, size=2)
        px = np.asarray(img)[y, x].astype(int)
        color = tuple(np.where(px > 125, px - 70, px + 70).tolist())
        draw = ImageDraw.Draw(img)
        if variant == "proxy_line":
            draw.line((x, y, x + size // 9, y + size // 22), fill=color, width=2)
        else:
            draw.ellipse((x, y, x + size // 25, y + size // 25), fill=color)
    return F.normalize(F.to_tensor(img), (.485, .456, .406), (.229, .224, .225))


@torch.inference_mode()
def features(files, backbone, size, variant="none"):
    model, captured = model_for(backbone)
    output = defaultdict(list)
    for start in range(0, len(files), 8):
        batch = torch.stack([transform_image(p, size, variant)
                             for p in files[start:start + 8]]).to(DEVICE)
        model(batch)
        for key, fm in captured.items():
            local = nnf.avg_pool2d(fm, 3, stride=1, padding=1, count_include_pad=False)
            aligned = nnf.adaptive_avg_pool2d(local, (14, 14))
            output[key].append(aligned.permute(0, 2, 3, 1).flatten(1, 2).cpu().half())
    captured.clear()
    return {key: torch.cat(parts) for key, parts in output.items()}


def select(feats, layers, indices=None):
    keys = layers.split("+")
    return torch.cat([feats[k] if indices is None else feats[k][indices]
                      for k in keys], dim=-1).float()


@torch.inference_mode()
def coreset(patches, ratio, seed, reference_images=None):
    rows = patches.flatten(0, 1)
    rng = torch.Generator().manual_seed(seed)
    count = max(1, round(ratio * (reference_images or len(patches)) * patches.shape[1]))
    # Seeded candidate pool and a random projection keep greedy k-center feasible on CPU.
    candidates = rows[torch.randperm(len(rows), generator=rng)[:max(6000, count)]].to(DEVICE)
    projection = torch.randn((rows.shape[1], 32), generator=rng).to(DEVICE) / 32 ** .5
    projected = candidates @ projection
    nearest = torch.full((len(candidates),), float("inf"), device=DEVICE)
    chosen = []
    index = 0
    for _ in range(count):
        chosen.append(index)
        distance = (projected - projected[index]).square().sum(dim=1)
        nearest = torch.minimum(nearest, distance)
        nearest[index] = -1
        index = int(nearest.argmax())
    return candidates[chosen]


@torch.inference_mode()
def predict(patches, bank):
    chunks = []
    bank_norm = bank.square().sum(1)[None, :]
    for batch in patches.split(4):
        x = batch.flatten(0, 1).to(DEVICE)
        squared = x.square().sum(1)[:, None] + bank_norm - 2 * (x @ bank.T)
        chunks.append(squared.amin(1).clamp_min(0).sqrt().reshape(len(batch), 14, 14).cpu())
    heatmaps = torch.cat(chunks).numpy()
    return heatmaps.max(axis=(1, 2)), heatmaps


def tuning_configs():
    yield BASE, "reference"
    for position, values in enumerate([("mobilenet_v3_large", "efficientnet_b0"),
                                      ("early+mid", "mid", "deep"),
                                      (232, 240, 256), (.01, .03, .05)]):
        for value in values:
            config = list(BASE)
            config[position] = value
            yield tuple(config), ("backbone", "layers", "size", "coreset")[position]


def config_row(config):
    return dict(zip(("backbone", "layers", "size", "coreset"), config))


def tune(root):
    train, val, _ = paths(root, "tile", 0)
    rows = []
    current = None
    for cfg, axis in tuning_configs():
        backbone, layers, size, ratio = cfg
        if current != (backbone, size):
            train_bank = features(train, backbone, size)
            normal = features(val, backbone, size)
            line = features(val, backbone, size, "proxy_line")
            spot = features(val, backbone, size, "proxy_spot")
            current = backbone, size
        bank = coreset(select(train_bank, layers), ratio, 0)
        scores = [predict(select(group, layers), bank)[0] for group in (normal, line, spot)]
        labels = np.repeat([0, 1], [len(val), len(val)])
        a, b = [roc_auc_score(labels, np.concatenate((scores[0], anomaly)))
                for anomaly in scores[1:]]
        row = {"axis": axis, **config_row(cfg), "proxy_line_auc": a,
               "proxy_spot_auc": b, "mean_proxy_auc": (a + b) / 2}
        rows.append(row)
        save_csv("patchcore_tuning", rows)
        print(row, flush=True)
    winner = max(rows, key=lambda row: row["mean_proxy_auc"])
    cfg = tuple(winner[name] for name in config_row(BASE))
    (RESULTS / "selected_config.json").write_text(json.dumps(config_row(cfg), indent=2))
    return cfg


def evaluate(labels, scores, threshold):
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    tn, fp, fn, tp = confusion_matrix(labels, scores > threshold, labels=[0, 1]).ravel()
    return dict(auroc=roc_auc_score(labels, scores), recall_at_10fpr=max(tpr[fpr <= .1]),
                threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp,
                recall=tp / (tp + fn), false_alarm_rate=fp / (fp + tn))


def run_final(root, config):
    backbone, layers, size, ratio = config
    all_rows, all_scores, split_rows = [], [], []
    for category in CATEGORIES:
        first_train, first_val, test = paths(root, category, 0)
        normal = sorted(first_train + first_val)
        idx = {p: i for i, p in enumerate(normal)}
        test_x = select(features(test, backbone, size), layers)
        labels = np.array([int(path.parent.name != "good") for path in test])
        original = features(normal, backbone, size)

        for seed in SEEDS:
            train, val, _ = paths(root, category, 0)
            split_rows.append(dict(category=category, seed=seed, train=len(train),
                                   val=len(val), test_good=int(sum(labels == 0)),
                                   test_defect=int(sum(labels == 1))))
        for aug in AUGS:
            addition = features(normal, backbone, size, aug) if aug != "none" else None
            for seed in SEEDS:
                train, val, _ = paths(root, category, 0)
                train_idx = [idx[path] for path in train]
                val_idx = [idx[path] for path in val]
                train_x = select(original, layers, train_idx)
                if addition is not None:
                    train_x = torch.cat((train_x, select(addition, layers, train_idx)))
                bank = coreset(train_x, ratio, seed, reference_images=len(train))
                val_scores, _ = predict(select(original, layers, val_idx), bank)
                threshold = float(np.quantile(val_scores, .9, method="higher"))
                scores, heatmaps = predict(test_x, bank)
                row = dict(category=category, seed=seed, augmentation=aug, **config_row(config),
                           **evaluate(labels, scores, threshold))
                all_rows.append(row)
                if aug == "none":
                    for path, score, label in zip(test, scores, labels):
                        all_scores.append(dict(category=category, seed=seed,
                                               image=path.relative_to(root).as_posix(),
                                               label=int(label), score=float(score),
                                               threshold=threshold, prediction=int(score > threshold)))
                    if seed == 0:
                        np.savez_compressed(RESULTS / f"{category}_heatmaps.npz", heatmaps=heatmaps)
                print(row, flush=True)
            save_csv("patchcore_runs", all_rows)
            save_csv("patchcore_scores", all_scores)
            save_csv("patchcore_splits", split_rows)


def runtime(cache):
    torch.set_num_threads(min(6, torch.get_num_threads()))
    if cache.is_dir():
        torch.hub.set_dir(str(cache))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".torch-cache"))
    parser.add_argument("--stage", choices=["all", "tune", "final"], default="all")
    args = parser.parse_args()
    runtime(args.cache)
    RESULTS.mkdir(exist_ok=True)
    print(f"Device: {DEVICE}", flush=True)
    if args.stage != "final":
        config = tune(args.dataset)
    else:
        config = tuple(json.loads((RESULTS / "selected_config.json").read_text()).values())
    if args.stage != "tune":
        run_final(args.dataset, config)


if __name__ == "__main__":
    main()


