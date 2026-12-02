# Track B · Small-Data Defect Detection

CISE2181 Machine Learning midterm. MVTec AD categories: tile (texture), toothbrush and transistor (objects).

## Reproduce

Use Python 3.12. Install compatible PyTorch and torchvision builds for your platform, then install the remaining dependencies.

```powershell
python -m pip install -r track_b/requirements.txt
python track_b/patchcore.py "C:/path/to/extracted/mvtec_ad"
python track_b/supervised.py "C:/path/to/extracted/mvtec_ad"
```

The dataset path must contain the category folders directly. The same commands work from this folder by dropping the `track_b/` prefix. Model weights download via torchvision on first use. To use an existing PyTorch Hub cache, pass `--cache path/to/cache`; its weight files belong in the `checkpoints` subfolder. For the notebook, launch Jupyter beside `Track_B.ipynb` and edit the dataset setting in the first code cell.

- **Track B:** Per category, hold out 20% of official normal training images using fixed split seed 0. Fit the memory bank on the remaining normal training images. Tune on tile, with artificial lines and spots generated separately on normal validation images. Lock the highest mean proxy AUROC configuration, first setting on ties. Only the final runs access the official test images. Coreset seeds 0, 1, and 2 vary the candidate sample and projection while keeping the split fixed.
- **Augmentation:** Compare no augmentation, horizontal flip, 90° rotation, brightness gain and Gaussian blur. Each condition adds one transformed copy of each normal training image and uses the same memory-bank capacity as its no-augmentation control. Validation and test images are scored in their original orientation and appearance.
- **Track A comparison:** On transistor, take a 50% stratified held-out split of the official test set, then split off 20% of the development half. Train scratch, frozen and full fine-tuning ResNet-18 without augmentation. This supervised branch uses a different test protocol, so its scores are not direct comparisons to PatchCore.
- **Metrics:** Per-image AUROC, ROC recall at observed FPR ≤ 0.10, and confusion matrix at the normal validation 90th-percentile threshold. Track A likewise derives its threshold from validation normal scores. Mean ± sample standard deviation across seeds. No test labels influence model or threshold selection.
- **PatchCore implementation:** Frozen ImageNet feature maps, local average pooling, 14 × 14 alignment, projected greedy k-center over at most 6,000 sampled patches for this study, and exact nearest-neighbor distance in the coreset's original embedding space. Use the largest patch distance as the image score. This implementation uses neither anomalib nor PatchCore's optional image-score reweighting.
- **Outputs:** CSVs hold tuning, splits, final runs, per-image scores, and supervised losses. Seed 0 anomaly maps are saved for visualization. Dataset images and model weights should not be committed.
- **Attribution:** MVTec AD, Bergmann et al., CVPR 2019 and IJCV 2021, dataset CC BY-NC-SA 4.0. PatchCore, Roth et al., CVPR 2022. The supervised code adapts CISE2181 Topic 10, `Topic10_Transfer_Learning_MVTecAD.ipynb`. Codex assisted with implementation, execution, analysis, and report preparation.

Experiments were run with Python 3.12.16 on CPU using the listed package versions. The supervised reference uses batch size 4, up to 30 epochs, and patience 6. The tuning ranking is based on the proxy AUROC because the PatchCore pipeline has no gradient training-loss curve.

## Source fingerprints for the reported runs
- patchcore.py SHA-256 5541c425312b781aff8d29691b2bc3e12216a6bbbb143333890689243b2728de
- supervised.py SHA-256 c2db13209b3ab4558a863fb204e4dae4f7ee823aa66a8ff2a513303d2810de56
