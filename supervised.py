# Supervised baseline adapted from the CISE2181 Topic 10 course notebook.
import argparse
import random
import time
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
BATCH_SIZE = 4
EPOCHS = 30
PATIENCE = 6
SPLIT_SEED = 42
TARGET_FPR = .1
NUM_WORKERS = 0
SPLIT_DIR = Path(__file__).resolve().parent / "results"
SPLIT_DIR.mkdir(exist_ok=True)
def set_seed(seed: int):
    # Seed Python, NumPy, and PyTorch on CPU and CUDA.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



from sklearn.model_selection import train_test_split

def build_split(root, category, seed=SPLIT_SEED, heldout_frac=0.5, val_frac=0.2):
    csv = SPLIT_DIR / f"{category}_split_seed{seed}.csv"
    if csv.exists():  # Reuse the fixed split when it belongs to this dataset.
        saved = pd.read_csv(csv).fillna({"mask": ""})
        if Path(saved.iloc[0].path).is_relative_to(root.resolve()):
            return saved
    rows = []
    for dt_dir in sorted((Path(root) / category / "test").iterdir()):
        if not dt_dir.is_dir():
            continue
        for f in sorted(dt_dir.glob("*.png")):
            m = Path(root) / category / "ground_truth" / dt_dir.name / f"{f.stem}_mask.png"
            rows.append(dict(category=category, path=str(f.resolve()), defect_type=dt_dir.name,
                             label=int(dt_dir.name != "good"), mask=str(m.resolve()) if m.exists() else ""))
    df = pd.DataFrame(rows)
    dev, held = train_test_split(df, test_size=heldout_frac, stratify=df["defect_type"], random_state=seed)
    tr, va = train_test_split(dev, test_size=val_frac, stratify=dev["label"], random_state=seed)
    df["split"] = ""
    df.loc[tr.index, "split"] = "train"
    df.loc[va.index, "split"] = "val"
    df.loc[held.index, "split"] = "heldout"
    df.to_csv(csv, index=False)
    return df

SPLITS = {c: build_split(DATA_ROOT, c) for c in CATEGORIES}



def load_rgb(path, size=None):
    img = Image.open(path).convert("RGB")  # Normalize grayscale images to RGB.
    return img.resize((size, size), Image.BILINEAR) if size else img



IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

_CACHE = {}
def cached(path):
    if path not in _CACHE:
        _CACHE[path] = load_rgb(path, CACHE_SIZE)
    return _CACHE[path]

class RandomRot90:
    # Choose a right-angle rotation; object layout may be orientation sensitive.
    def __call__(self, img):
        k = random.randint(0, 3)
        return img.rotate(90 * k) if k else img
    def __repr__(self):
        return "RandomRot90()"

# Each augmentation lists the PIL-stage and tensor-stage transforms.
AUGMENTATIONS = {
    "none":    ([], []),
    "hflip":   ([T.RandomHorizontalFlip()], []),
    "vflip":   ([T.RandomVerticalFlip()], []),
    "rot90":   ([RandomRot90()], []),
    "rotate15":([T.RandomRotation(15)], []),
    "color":   ([T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)], []),
    "blur":    ([T.GaussianBlur(kernel_size=7, sigma=(0.5, 2.5))], []),
    "crop":    ([T.RandomResizedCrop(IMG_SIZE, scale=(0.4, 1.0), ratio=(0.9, 1.1))], []),
    "erasing": ([], [T.RandomErasing(p=0.5, scale=(0.02, 0.15))]),
}

def build_transform(aug="none", train=True, size=IMG_SIZE):
    pil_ops, tensor_ops = [], []
    if train:
        for name in aug.split("+"):
            p, t = AUGMENTATIONS[name]
            pil_ops += p; tensor_ops += t
    return T.Compose([T.Resize((size, size)), *pil_ops,
                      T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD), *tensor_ops])

class DefectDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.tf = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(cached(r["path"])), int(r["label"]), i

# Cache resized inputs before training.
t0 = time.time()
for df in SPLITS.values():
    for p in df["path"]:
        cached(p)
print(f"cached {len(_CACHE)} images in {time.time()-t0:.1f}s")
print(build_transform("hflip+erasing"))

WEIGHTS = {
    "resnet18":          models.ResNet18_Weights.IMAGENET1K_V1,
    "resnet50":          models.ResNet50_Weights.IMAGENET1K_V2,
    "mobilenet_v3_large":models.MobileNet_V3_Large_Weights.IMAGENET1K_V2,
    "efficientnet_b0":   models.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "vgg16":             models.VGG16_Weights.IMAGENET1K_V1,
}

def build_model(arch="resnet18", pretrained=True, num_classes=2):
    # Return the model and its newly initialized classification head.
    weights = WEIGHTS[arch] if pretrained else None
    m = getattr(models, arch)(weights=weights)
    if arch.startswith("resnet"):
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        head = m.fc
    else:  # Replace the last linear layer of the torchvision classifier.
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        head = m.classifier
    return m, head

def count_params(m, trainable_only=False):
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)



from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

def recall_at_fpr(y, s, target=TARGET_FPR):
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= target].max())

def pick_threshold(y_val, s_val, target=TARGET_FPR):
    # Find the lowest cutoff respecting the validation normal-image error budget.
    # With few normal images, the feasible false-alarm rates are coarse.
    s_good = np.sort(np.asarray(s_val)[np.asarray(y_val) == 0])
    if len(s_good) == 0:
        return 0.5
    k = int(np.floor(target * len(s_good)))
    thr = s_good[len(s_good) - 1 - k] if k < len(s_good) else s_good[0]
    return float(np.nextafter(thr, 1.0))  # Exclude scores equal to thr.

def compute_metrics(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(auroc=roc_auc_score(y, s), recall_at_10fpr=recall_at_fpr(y, s),
                threshold=thr, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                recall=float(tp / max(tp + fn, 1)), false_alarm_rate=float(fp / max(fp + tn, 1)))

MODES = {
    #                pretrained, train_backbone, backbone_lr, head_lr
    "scratch":        (False, True,  1e-3, 1e-3),
    "frozen":         (True,  False, 0.0,  1e-3),
    "finetune":       (True,  True,  1e-4, 1e-4),
    "discriminative": (True,  True,  1e-4, 1e-3),
}

def make_loader(df, aug, train, seed):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(DefectDataset(df, build_transform(aug, train=train)),
                      batch_size=BATCH_SIZE, shuffle=train, generator=g if train else None,
                      num_workers=NUM_WORKERS, drop_last=False)

def keep_frozen_bn_in_eval(model):
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in mod.parameters()):
            mod.eval()

@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ss, idx, loss_sum = [], [], [], 0.0
    for x, y, i in loader:
        logits = model(x.to(DEVICE))
        loss_sum += F.cross_entropy(logits, y.to(DEVICE), reduction="sum").item()
        ss.append(torch.softmax(logits, 1)[:, 1].cpu()); ys.append(y); idx.append(i)
    return torch.cat(ys).numpy(), torch.cat(ss).numpy(), torch.cat(idx).numpy(), loss_sum / len(loader.dataset)

def run_experiment(category, mode="finetune", arch="resnet18", aug="none", seed=0,
                   weight_decay=0.05, epochs=EPOCHS, patience=PATIENCE, verbose=False, keep_model=False):
    set_seed(seed)
    df = SPLITS[category]
    tr, va, ho = (df[df.split == s] for s in ("train", "val", "heldout"))
    dl_tr, dl_va, dl_ho = make_loader(tr, aug, True, seed), make_loader(va, aug, False, seed), make_loader(ho, aug, False, seed)

    pretrained, train_backbone, lr_bb, lr_head = MODES[mode]
    model, head = build_model(arch, pretrained)
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        p.requires_grad = train_backbone or id(p) in head_ids
    model.to(DEVICE)

    groups = [{"params": list(head.parameters()), "lr": lr_head}]
    bb = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    if bb:
        groups.append({"params": bb, "lr": lr_bb})
    opt = torch.optim.AdamW(groups, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Balance the two classes in the training loss.
    counts = np.bincount(tr["label"], minlength=2)
    class_w = torch.tensor(len(tr) / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_w)

    best_loss, best_state, best_ep, bad, hist = float("inf"), None, 0, 0, []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        if not train_backbone:
            keep_frozen_bn_in_eval(model)
        tl = 0.0
        for x, y, _ in dl_tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward(); opt.step()
            tl += loss.item() * len(y)
        sched.step()
        yv, sv, _, vl = predict(model, dl_va)
        vauc = roc_auc_score(yv, sv) if len(set(yv)) > 1 else float("nan")
        hist.append(dict(epoch=ep, train_loss=tl / len(tr), val_loss=vl, val_auroc=vauc))
        if verbose:
            print(f"  ep {ep:2d} train_loss {tl/len(tr):.4f} val_loss {vl:.4f} val_auroc {vauc:.3f}")
        if vl < best_loss - 1e-4:
            best_loss, best_ep, bad = vl, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)

    yv, sv, _, _ = predict(model, dl_va)
    thr = pick_threshold(yv, sv)
    yh, sh, ih, _ = predict(model, dl_ho)  # Evaluate the held-out split once.
    res = dict(category=category, mode=mode, arch=arch, aug=aug, seed=seed,
               best_epoch=best_ep, secs=round(time.time() - t0, 1), **compute_metrics(yh, sh, thr))
    scores = ho.iloc[ih].assign(score=sh)
    return res, pd.DataFrame(hist), scores, (model.cpu() if keep_model else None)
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
