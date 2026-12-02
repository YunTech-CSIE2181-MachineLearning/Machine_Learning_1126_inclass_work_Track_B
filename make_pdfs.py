from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Table, TableStyle

HERE = Path(__file__).resolve().parent
DATA = HERE / "results"
CATEGORIES = ("tile", "toothbrush", "transistor")
AUGS = ("none", "flip", "rotate", "jitter", "blur")
W, H = letter
LEFT = 44
GUTTER = 18
COLUMN = (W - 2 * LEFT - GUTTER) / 2
RIGHT = LEFT + COLUMN + GUTTER
INK = colors.HexColor("#171717")

STYLE = {
    "body": ParagraphStyle("body", fontName="Times-Roman", fontSize=10,
                           leading=12, alignment=TA_JUSTIFY, spaceAfter=6),
    "heading": ParagraphStyle("heading", fontName="Times-Bold", fontSize=11,
                              leading=13, spaceAfter=5),
    "caption": ParagraphStyle("caption", fontName="Times-Roman", fontSize=8.5,
                              leading=10, spaceAfter=6),
    "title": ParagraphStyle("title", fontName="Times-Roman", fontSize=22,
                            leading=24, alignment=TA_CENTER, spaceAfter=9),
    "author": ParagraphStyle("author", fontName="Times-Roman", fontSize=11,
                             leading=14, alignment=TA_CENTER, spaceAfter=18),
}


def read(name):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def metric(rows, key):
    values = [float(row[key]) for row in rows]
    return f"{stats.mean(values):.3f} ± {stats.stdev(values):.3f}"


def mean(rows, key):
    return stats.mean(float(row[key]) for row in rows)


def matches(rows, **values):
    return [row for row in rows if all(row[key] == str(value) for key, value in values.items())]


def column(canvas, x, y, cells, width=COLUMN):
    for kind, content in cells:
        if kind in STYLE:
            obj = Paragraph(content, STYLE[kind])
            _, height = obj.wrap(width, H)
            obj.drawOn(canvas, x, y - height)
            y -= height + STYLE[kind].spaceAfter
        elif kind == "table":
            cols = len(content[0])
            obj = Table(content, colWidths=[width / cols] * cols)
            obj.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("LINEABOVE", (0, 0), (-1, 0), .6, INK),
                ("LINEBELOW", (0, 0), (-1, 0), .45, INK),
                ("LINEBELOW", (0, -1), (-1, -1), .6, INK),
            ]))
            _, height = obj.wrap(width, H)
            obj.drawOn(canvas, x, y - height)
            y -= height + 7
        elif kind == "image":
            img = ImageReader(str(content))
            iw, ih = img.getSize()
            h = width * ih / iw
            canvas.drawImage(img, x, y - h, width, h)
            y -= h + 5
        if y < 43:
            raise RuntimeError(f"Column overflow at page {canvas.getPageNumber()} and {y}")
    return y


def finish(canvas):
    canvas.setFont("Times-Roman", 8)
    canvas.drawCentredString(W / 2, 28, str(canvas.getPageNumber()))
    canvas.showPage()


def load(path, size):
    with Image.open(path) as img:
        return img.convert("RGB").resize(size, Image.Resampling.LANCZOS)


def figure_font(size):
    return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)


def crop_example(root):
    category = root / "tile"
    for p in sorted((category / "ground_truth").glob("*/*_mask.png")):
        relative = Path(p.parent.name) / p.name.replace("_mask.png", ".png")
        with Image.open(p) as mask:
            box = mask.getbbox()
            if box is None:
                continue
            w, h = mask.size
        cw, ch = round(w * .65), round(h * .65)
        corners = [(0, 0), (0, h - ch), (w - cw, 0), (w - cw, h - ch)]
        for x, y in corners:
            if x >= box[2] or y >= box[3] or x + cw <= box[0] or y + ch <= box[1]:
                with Image.open(category / "test" / relative) as original:
                    sheet = Image.new("RGB", (610, 326), "white")
                    sheet.paste(original.convert("RGB").resize((300, 300)), (0, 0))
                    sheet.paste(original.crop((x, y, x + cw, y + ch)).convert("RGB").resize((300, 300)), (310, 0))
                draw = ImageDraw.Draw(sheet)
                draw.rectangle(tuple(300 * v / dimension for v, dimension in zip(box, (w, h, w, h))),
                               outline="#f26330", width=4)
                draw.rectangle((300*x/w, 300*y/h, 300*(x+cw)/w-1, 300*(y+ch)/h-1),
                               outline="#66c5df", width=3)
                draw.text((0, 304), "Original and mask bounds", fill="black", font=figure_font(17))
                draw.text((310, 304), "Crop contains no defect pixels", fill="black", font=figure_font(17))
                sheet.save(DATA / "crop_example.jpg", quality=93)
                return relative.as_posix()
    raise RuntimeError("No crop excludes the entire mask")


def error_examples(root, scores):
    errors = [r for r in scores if r["seed"] == "0" and r["label"] != r["prediction"]]
    order = lambda r: abs(float(r["score"]) / float(r["threshold"]) - 1)
    groups = [sorted(matches(errors, label=label), key=order, reverse=True)[:3] for label in (1, 0)]
    if min(map(len, groups)) < 3:
        raise RuntimeError("Fewer than three examples per error type for seed 0")
    rows = sum(groups, [])
    sheet = Image.new("RGB", (642, 472), "white")
    draw = ImageDraw.Draw(sheet)
    palette = np.array([[0, 0, 90], [120, 20, 140], [245, 80, 50], [255, 240, 90]])
    cache = {}
    for i, row in enumerate(rows):
        cat = row["category"]
        if cat not in cache:
            test = sorted((root / cat / "test").glob("*/*.png"))
            with np.load(DATA / f"{cat}_heatmaps.npz") as data:
                cache[cat] = dict(zip([p.relative_to(root).as_posix() for p in test], data["heatmaps"]))
        img = load(root / row["image"], (101, 101))
        heat = cache[cat][row["image"]]
        normalized = (heat - heat.min()) / max(float(np.ptp(heat)), 1e-6)
        mapped = (normalized * (len(palette) - 1)).astype(int)
        tint = Image.fromarray(np.uint8(palette[mapped])).resize(img.size, Image.Resampling.BILINEAR)
        col, line = i % 3, i // 3
        x, y = col * 214, line * 236
        sheet.paste(img, (x, y))
        sheet.paste(Image.blend(img, tint, .5), (x + 103, y))
        typ = "FN" if i < 3 else "FP"
        path = Path(row["image"])
        draw.text((x, y+105), f"{typ}{col+1} {cat} {path.stem}", fill="black", font=figure_font(17))
        draw.text((x, y+126), f"{path.parent.name}  •  {float(row['score'])/float(row['threshold']):.2f}× threshold",
                  fill="black", font=figure_font(14))
    # The bottom halves leave room to insert defect masks for the indicated false negatives.
    for i, row in enumerate(rows[:3]):
        path = Path(row["image"])
        mask = root / row["category"] / "ground_truth" / path.parent.name / f"{path.stem}_mask.png"
        if mask.is_file():
            sheet.paste(load(mask, (70, 70)), (i * 214, 148))
            draw.text((i * 214+74, 167), "True defect\nmask", fill="black", font=figure_font(15))
    sheet = sheet.crop((0, 0, 642, 387))
    sheet.save(DATA / "error_cases.jpg", quality=94)
    return rows


def supervised_curves():
    history = matches(read("supervised_losses"), seed=0)
    modes = ("scratch", "frozen", "finetune")
    traces = {mode: matches(history, mode=mode) for mode in modes}
    ordered = sorted(modes, key=lambda mode: min(float(r["val_loss"]) for r in traces[mode]))
    selected = [ordered[0], ordered[-1]]
    n = max(len(traces[mode]) for mode in selected)
    loss = [float(r[key]) for mode in selected for r in traces[mode]
            for key in ("train_loss", "val_loss")]
    low = math.floor(math.log10(max(min(loss), 1e-6)))
    high = max(low + 1, math.ceil(math.log10(max(loss))))
    sheet = Image.new("RGB", (640, 272), "white")
    draw = ImageDraw.Draw(sheet)
    label = figure_font(15)
    for i, mode in enumerate(selected):
        left = 46 + i * 315
        top, width, height = 38, 247, 170
        draw.text((left, 10), ("Lowest" if i == 0 else "Highest") +
                  f" best validation loss · {mode}", font=label, fill="black")
        draw.line((left, top, left, top+height, left+width, top+height), fill="black", width=2)
        for exponent in range(low, high + 1):
            y = top + height - round(height * (exponent-low) / (high-low))
            draw.text((left-43, y-7), f"{10**exponent:g}", font=label, fill="black")
            draw.line((left-4, y, left, y), fill="black", width=2)
        for step in (1, n):
            x = left + round(width * (step-1) / max(n-1, 1))
            draw.text((x-4, top+height+5), str(step), font=label, fill="black")
        for key, color in (("train_loss", "#1a5686"), ("val_loss", "#a73522")):
            dots = [(left+width*(int(r["epoch"])-1)/max(n-1, 1),
                     top+height*(high-math.log10(max(float(r[key]), 1e-6)))/(high-low)) for r in traces[mode]]
            draw.line(dots, fill=color, width=3)
        draw.text((left+95, top+height+5), "epoch", font=label, fill="black")
    for x, label_text, color in ((133, "Training loss", "#1a5686"),
                                 (340, "Validation loss", "#a73522")):
        draw.line((x, 253, x+25, 253), fill=color, width=3)
        draw.text((x+33, 245), label_text, font=label, fill="black")
    path = DATA / "supervised_curves.jpg"
    sheet.save(path, quality=94)
    return path


def report(root, author, contribution):
    runs, scores, tunes, split, supervised = (read(n) for n in (
        "patchcore_runs", "patchcore_scores", "patchcore_tuning", "patchcore_splits",
        "supervised_runs"))
    config = json.loads((DATA / "selected_config.json").read_text())
    assert len(runs) == 45 and len(tunes) == 12 and len(supervised) == 9
    crop_name = crop_example(root)
    errors = error_examples(root, scores)
    base = matches(runs, augmentation="none")
    avg_auc = mean(base, "auroc")
    avg_recall = mean(base, "recall_at_10fpr")
    chosen = max(tunes, key=lambda r: float(r["mean_proxy_auc"]))
    aug_table = [["Train variant", *CATEGORIES, "Macro diff."]]
    for aug in AUGS[1:]:
        paired = {}
        for cat in CATEGORIES:
            paired[cat] = [
                float(matches(runs, category=cat, seed=seed, augmentation=aug)[0]["auroc"])
                - float(matches(base, category=cat, seed=seed)[0]["auroc"])
                for seed in range(3)]
        macro = [stats.mean(paired[cat][seed] for cat in CATEGORIES) for seed in range(3)]
        groups = [*paired.values(), macro]
        values = [f"{stats.mean(group):+.3f}±{stats.stdev(group):.3f}" for group in groups]
        aug_table.append([aug, *(v.replace("0.", ".") for v in values)])
    labels = {"resnet18": "R18", "mobilenet_v3_large": "MobileNet", "efficientnet_b0": "EffNet"}
    tune_table = [["Backbone", "Layers", "Pixels", "Bank", "Proxy AUC"]]
    for r in tunes:
        tune_table.append([labels[r["backbone"]], r["layers"], r["size"],
                           f"{100*float(r['coreset']):.0f}%", f"{float(r['mean_proxy_auc']):.3f}"])
    main_table = [["Category", "AUROC", "R @ 10% FPR"]]
    counts = [["Category", "Train", "Val", "Test good", "Test defect"]]
    cm = [["Category", "TN", "FP", "FN", "TP"]]
    for cat in CATEGORIES:
        group = matches(base, category=cat)
        main_table.append([cat, metric(group, "auroc"), metric(group, "recall_at_10fpr")])
        r = matches(split, category=cat, seed=0)[0]
        counts.append([cat, *(r[k] for k in ("train", "val", "test_good", "test_defect"))])
        cm.append([cat, *(f"{mean(group,k):.1f} ± {stats.stdev(float(v[k]) for v in group):.1f}"
                          for k in ("tn", "fp", "fn", "tp"))])
    by_seed = [{"auroc": mean(matches(base, seed=s), "auroc"),
                "recall_at_10fpr": mean(matches(base, seed=s), "recall_at_10fpr")} for s in range(3)]
    main_table.append(["Macro", metric(by_seed, "auroc"), metric(by_seed, "recall_at_10fpr")])
    sup = [["Training", "AUROC", "R @ 10% FPR"]]
    for mode in ("scratch", "frozen", "finetune"):
        group = matches(supervised, mode=mode)
        sup.append([mode, metric(group, "auroc"), metric(group, "recall_at_10fpr")])
    diff_rows = []
    for aug in AUGS:
        group = matches(runs, augmentation=aug)
        diff_rows.append((aug, mean(group, "auroc") - avg_auc))
    best_aug, effect = max(diff_rows, key=lambda x: x[1])
    rotation_deltas = {
        cat: mean(matches(runs, category=cat, augmentation="rotate"), "auroc") -
        mean(matches(base, category=cat), "auroc")
        for cat in CATEGORIES
    }
    rotation_summary = ", ".join(f"{cat} {delta:+.3f}" for cat, delta in rotation_deltas.items())
    toothbrush_jitter = (
        mean(matches(runs, category="toothbrush", augmentation="jitter"), "auroc")
        - mean(matches(base, category="toothbrush"), "auroc")
    )
    weakest_cat = min(CATEGORIES, key=lambda cat: mean(matches(base, category=cat), "auroc"))
    hardest_name = min(tunes, key=lambda r: float(r["mean_proxy_auc"]))
    standout = max(matches(runs, augmentation="none"), key=lambda r: float(r["false_alarm_rate"]))
    sup_best = max(("scratch", "frozen", "finetune"),
                   key=lambda mode: mean(matches(supervised, mode=mode), "auroc"))
    conf = Path(DATA / "transistor_split_seed42.csv")
    with conf.open(encoding="utf-8") as stream:
        supervision_split = list(csv.DictReader(stream))
    ntrain, nval, ntest = [len(matches(supervision_split, split=s)) for s in ("train", "val", "heldout")]
    figure_details = describe_errors(root, errors)
    curves = supervised_curves()

    if any(ord(char) > 255 for char in author + contribution):
        pdfmetrics.registerFont(TTFont("AuthorUnicode", "C:/Windows/Fonts/msjh.ttc", subfontIndex=0))
        author_markup = f'<font name="AuthorUnicode">{escape(author)}</font>'
        contribution_markup = f'<font name="AuthorUnicode">{escape(contribution)}</font>'
    else:
        author_markup = escape(author)
        contribution_markup = escape(contribution)
    pdf = Canvas(str(HERE / "Track_B_IEEE_Report.pdf"), pagesize=letter)
    pdf.setTitle("Small-Data Defect Detection with PatchCore")
    pdf.setAuthor(author)
    y = column(pdf, LEFT, 740, [
        ("title", "Small-Data Defect Detection with PatchCore"),
        ("author", f"{author_markup}<br/>CISE2181 Machine Learning, Fall 2026<br/>National Yunlin University of Science and Technology"),
    ], W - 2 * LEFT)
    column(pdf, LEFT, y, [
        ("body", f"<b>Abstract—</b> Industrial inspection must identify rare defects from abundant good parts. We use a PatchCore implementation with frozen ImageNet features, a projected coreset and nearest-neighbor scoring on tile, toothbrush and transistor images from MVTec AD. A 12-setting search uses only synthetic perturbations of normal validation images. The unaugmented model averages {avg_auc:.3f} image AUROC and {avg_recall:.3f} recall at 10% false-alarm rate across categories. We examine four normal-image transformations, summarize a separate supervised ResNet-18 comparison, and inspect missed defects and false alarms."),
        ("body", "<b>Index Terms—</b> anomaly detection, defect inspection, PatchCore, MVTec AD."),
        ("heading", "I. Introduction"),
        ("body", "A visual quality-control system must learn useful visual features despite few defective examples. In Track B we use only normal images to build a reference bank, and flag image regions whose features are distant from that bank. Repetitive textures and spatially structured objects provide different tests of the approach."),
        ("heading", "II. Data and Splits"),
        ("body", "MVTec AD supplies normal images for official training and defect-free and defective images for official test [1], [2]. Tile is a texture. Toothbrush and transistor are structured objects. The toothbrush data test bristle defects, while transistor includes placement and component defects. For each category, a fixed seeded permutation reserves the final 20% of the normal training images for validation. Test images and masks do not participate in this split."),
        ("caption", "TABLE I. TRACK B SPLIT COUNTS, FIXED ACROSS RUNS"),
        ("table", counts),
    ])
    column(pdf, RIGHT, y, [
        ("heading", "III. PatchCore Method"),
        ("body", "Each RGB input is resized to a square and normalized using ImageNet statistics. A frozen ImageNet backbone supplies intermediate feature maps. We average a local 3 × 3 neighborhood, pool each layer to a 14 × 14 grid and concatenate selected layers. Each grid position becomes a patch descriptor."),
        ("body", "A seeded sample of at most 6,000 normal descriptors is projected to 32 dimensions. Greedy farthest-first selection approximates a k-center coreset in that projected space. The bank retains the original features of the selected patches. We use the nearest Euclidean training-patch distance for each test patch and take the maximum distance as the image score, omitting the optional PatchCore reweighting [3]."),
        ("body", "For the confusion matrix, we use the empirical 90th percentile of normal validation scores, rounded upward to an observed score. A test image is flagged only when its score exceeds this threshold. High validation scores represent rare in-distribution variation. Calibration can shift when the test distribution differs."),
        ("heading", "IV. Evaluation Protocol"),
        ("body", "We report image-level AUROC and the highest empirical ROC recall at a false-alarm rate no greater than 10%. This ROC metric is separate from the validation-threshold operating point. Seeds 0, 1 and 2 vary coreset sampling and projection while keeping the image split fixed. We summarize mean ± sample standard deviation. The macro summary averages the three categories within each seed."),
    ])
    finish(pdf)

    column(pdf, LEFT, 740, [
        ("heading", "V. Hyperparameter Study"),
        ("body", "Tile and seed 0 are used for the study. Our configurations vary either backbone, selected layers, square image size or coreset fraction from the reference setting. Alternatives are explored independently around that reference, yielding 12 configurations. Layer names indicate corresponding early, middle or deep stages within a backbone."),
        ("body", "Validation has only normal images. To rank configurations, we create one narrow line and one spot proxy per normal validation image. Each proxy is scored separately against the original good images, then the two validation AUROCs are averaged. The synthetic images remain outside the bank. The first maximum wins ties."),
        ("caption", "TABLE II. TILE VALIDATION PROXY AUROC"),
        ("table", tune_table),
        ("body", f"The highest proxy AUROC is {float(chosen['mean_proxy_auc']):.3f} ({float(chosen['proxy_line_auc']):.3f} line, {float(chosen['proxy_spot_auc']):.3f} spot); the lowest is {float(hardest_name['mean_proxy_auc']):.3f}. We fix {config['backbone']}, {config['layers']} features, {config['size']} px and {100*config['coreset']:.0f}% coreset for the final comparison. Proxy ranking may favor artificial contrast boundaries and generalize poorly to structural defects."),
    ])
    column(pdf, RIGHT, 740, [
        ("heading", "VI. Held-Out Results"),
        ("caption", "TABLE III. UNAUGMENTED PATCHCORE, THREE SEEDS"),
        ("table", main_table),
        ("body", f"{weakest_cat.capitalize()} had the lowest mean AUROC of the three categories. A nearest-patch method can score repeated or familiar-looking local regions as normal even when their global arrangement is wrong. The toothbrush bank has 48 training images, so normal bristle appearances may be underrepresented. With 12 good test images, the 10% false-alarm limit permits at most one false alarm."),
        ("caption", "TABLE IV. CONFUSION COUNTS AT VALIDATION THRESHOLDS"),
        ("table", cm),
        ("body", f"In the most false-alarm-prone seed/category run, the validation-calibrated threshold flagged {standout['fp']} of {int(standout['fp'])+int(standout['tn'])} actual good images ({float(standout['false_alarm_rate']):.1%}, {standout['category']}, seed {standout['seed']}). The achieved operating point can differ from the 10% ROC reporting target."),
        ("heading", "VII. Supervised Track A Reference"),
        ("body", f"We adapt the course notebook [4] for transistor. An independent 50/50 split of the official test set is stratified by defect type. The development half is split into {ntrain} training and {nval} validation images, with {ntest} held out. Three unaugmented ResNet-18 modes use weighted cross-entropy, AdamW and validation-loss early stopping. The frozen model learns its classifier head only."),
        ("caption", "TABLE V. TRANSISTOR SUPERVISED REFERENCE, THREE SEEDS"),
        ("table", sup),
        ("body", f"The mode with the highest mean AUROC is {sup_best}. The supervised reference learns from labeled defects and uses its own held-out subset. Its scores characterize transfer learning under Track A's protocol."),
    ])
    finish(pdf)

    column(pdf, LEFT, 740, [
        ("heading", "VIII. Augmentation and Error Analysis"),
        ("body", "We test horizontal mirroring, 90° counterclockwise rotation, brightness gain (1.25×) and Gaussian blur (1.3-pixel radius) one at a time. Each intervention adds a transformed copy of every training image while holding the memory-bank size fixed. Validation and test views are kept unchanged."),
        ("caption", "TABLE VI. PAIRED AUROC CHANGE, MEAN ± SD"),
        ("table", aug_table),
        ("body", f"The best macro condition including the control was {best_aug} (AUROC change {effect:+.3f}). Brightness gain changed toothbrush AUROC by {toothbrush_jitter:+.3f}, which may reflect better coverage of normal bristle appearance under lighting variation. The mean AUROC changes from rotation were {rotation_summary}. In transistor images, a right-angle rotation also turns the vertical board traces and shifts the leads away from the expected camera orientation. Blur can downplay sharp detail. These are hypotheses about the observed differences."),
        ("image", DATA / "crop_example.jpg"),
        ("caption", f"Fig. 1. Label-breaking diagnostic using tile/{crop_name}. The orange box marks the true defect's mask bounds and cyan shows the crop. No labeled defect pixels survive in the cropped view. Cropping is an illustration, separate from the four quantified conditions."),
        ("body", "An aggressive crop applied blindly to defect-labeled images can retain a nominal defect label after removing all defect evidence. In normal-only training, transforms can instead make a synthetic image violate the expected geometry of a good object. This changes what the memory bank learns to accept."),
    ])
    column(pdf, RIGHT, 740, [
        ("heading", "A. Selected failure cases"),
        ("body", "The examples use the control model at seed 0. We rank by the absolute relative distance from the validation threshold, retaining the three highest-margin errors in each direction. The color overlay is normalized within each image and shows relative patch distances, so its colors cannot be compared across images."),
        ("image", DATA / "error_cases.jpg"),
        ("caption", "Fig. 2. Three missed defects (top, with supplied masks) and three false alarms (bottom). Each pair shows RGB at left and the PatchCore distance overlay at right. The ratio compares the image score with its validation threshold."),
        *[("body", detail) for detail in figure_details],
    ])
    finish(pdf)

    column(pdf, LEFT, 740, [
        ("heading", "IX. Conclusions and Limitations"),
        ("body", "The normal-only pipeline provides a reproducible image-level baseline across one texture and two structured objects. It localizes unusually distant patches and enables visual diagnosis of failure modes. The separate supervised experiment confirms that changing how pretrained features are used can affect results when defect labels are available."),
        ("body", "Only tile contributes to tuning. Lines and spots cover a narrow family of synthetic changes and provide incomplete guidance for transistor geometry or naturally occurring surface changes. The 14 × 14 alignment and local averaging reduce spatial detail. As a result, small defects may contribute little to the image score and global misplacement can escape maximum patch scoring."),
        ("body", "The maximum distance also makes the classifier sensitive to unusual good patches. Validation contains relatively few normal examples, so its extreme quantile is sensitive to the sample and may calibrate differently on test. The three seeds measure coreset variation for one fixed split, not the uncertainty of dataset collection or future production conditions."),
        ("body", "Each augmentation is a fixed single transformation. This isolates the tested changes but covers fewer real acquisition conditions than a controlled camera-domain study. The label-breaking figure is a diagnostic example, not quantitative evidence for crop performance."),
        ("heading", "X. Contributions and AI-Tool Use"),
        ("body", contribution_markup),
        ("body", "Codex assisted with implementation, execution, result aggregation, figure preparation and drafting. The course notebook supplies the supervised training baseline."),
    ])
    column(pdf, RIGHT, 740, [
        ("heading", "Appendix. Supervised training curves"),
        ("image", curves),
        ("caption", "Fig. 3. Training and validation loss on a logarithmic scale for the two supervised seed-0 modes with the lowest and highest best validation loss. PatchCore fits a memory bank and has no gradient training-loss curve."),
        ("heading", "References"),
        ("caption", "[1] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, “MVTec AD — A comprehensive real-world dataset for unsupervised anomaly detection,” in Proc. IEEE/CVF CVPR, 2019."),
        ("caption", "[2] P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, “The MVTec anomaly detection dataset: A comprehensive real-world dataset for unsupervised anomaly detection,” Int. J. Comput. Vis., vol. 129, no. 4, 2021."),
        ("caption", "[3] K. Roth et al., “Towards total recall in industrial anomaly detection,” in Proc. IEEE/CVF CVPR, 2022."),
        ("caption", "[4] CISE2181 Machine Learning, “Topic 10: Transfer Learning × MVTec AD,” course notebook, National Yunlin University of Science and Technology, Fall 2026."),
    ])
    finish(pdf)
    pdf.save()


def describe_errors(root, errors):
    info = []
    maps = {}
    for i, row in enumerate(errors):
        label = f"FN{i+1}" if i < 3 else f"FP{i-2}"
        path = Path(row["image"])
        cat = row["category"]
        ratio = float(row["score"]) / float(row["threshold"])
        if cat not in maps:
            files = sorted((root / cat / "test").glob("*/*.png"))
            with np.load(DATA / f"{cat}_heatmaps.npz") as f:
                maps[cat] = dict(zip(files, f["heatmaps"]))
        heat = maps[cat][root / path]
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        if i < 3:
            with Image.open(root / cat / "ground_truth" / path.parent.name / f"{path.stem}_mask.png") as mask:
                gray = np.asarray(mask.convert("L"))
            coverage = np.mean(gray > 0) * 100
            h, w = gray.shape
            gh, gw = heat.shape
            region = gray[y*h//gh:(y+1)*h//gh, x*w//gw:(x+1)*w//gw]
            if np.any(region):
                clue = "The peak patch intersects the mask, but its distance is below the decision threshold."
            else:
                clue = "The peak patch misses the annotated region, consistent with weak localization."
            reason = f"The mask covers {coverage:.1f}% of the image. {clue}"
        else:
            vertical = "upper" if y < 5 else "lower" if y > 9 else "middle"
            horizontal = "left" if x < 5 else "right" if x > 9 else "center"
            detail = {
                "transistor": "board-hole boundaries or reflections",
                "toothbrush": "normal bristle arrangement or illumination variation",
                "tile": "normal texture or illumination variation",
            }[cat]
            reason = f"The score peaks at {vertical} {horizontal}. Sensitivity to {detail} is a possible cause."
        info.append(f"<b>{label}</b> {cat}/{path.parent.name}/{path.stem} scored {ratio:.2f}× threshold. {reason}")
    return info


def code_pdf():
    document = json.loads((HERE / "Track_B.ipynb").read_text(encoding="utf-8"))
    pdf = Canvas(str(HERE / "Track_B_Notebook_Code.pdf"), pagesize=letter)
    pdf.setTitle("Track B Notebook Code")
    margin, y = 38, 729

    def header():
        pdf.setFont("Helvetica-Bold", 12)
        pdf.drawString(margin, 754, "Track B · Notebook code")
        pdf.line(margin, 744, W-margin, 744)

    def footer():
        pdf.setFont("Helvetica", 8)
        pdf.drawRightString(W-margin, 27, f"Page {pdf.getPageNumber()}")
        pdf.showPage()

    def line(text, bold=False):
        nonlocal y
        if y < 44:
            footer()
            header()
            y = 729
        pdf.setFont("Courier-Bold" if bold else "Courier", 8)
        pdf.drawString(margin, y, text)
        y -= 10

    header()
    for i, cell in enumerate(document["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        line(f"Code cell {i}", bold=True)
        for text in "".join(cell["source"]).splitlines():
            text = text.expandtabs(4)
            while len(text) > 104:
                line(text[:104])
                text = "    " + text[104:]
            line(text)
        line("")
    footer()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--author", default="[Team members and student IDs]")
    parser.add_argument("--contribution", default="Individual contributions were not supplied.")
    args = parser.parse_args()
    report(args.dataset, args.author, args.contribution)
    code_pdf()
