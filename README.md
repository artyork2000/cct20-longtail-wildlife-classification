# Long-Tail Wildlife Species Classification (CCT-20 & ENA24)

Code and evaluation scripts for a controlled multi-seed study comparing training-time class-imbalance remedies on North American camera-trap imagery (**Caltech Camera Traps / CCT-20**) and an external regional benchmark (**ENA24**).

## Overview

We evaluate five training regimes using fine-tuned ResNet-18 models across three random seeds (`42`, `123`, `456`), alongside a zero-shot and frozen-backbone linear probe comparison using BioCLIP (`ViT-B/16`):

- `baseline` — Standard unweighted cross-entropy loss with light augmentation (`RandomResizedCrop` 0.85–1.0, horizontal flip).
- `class_weighted` — Inverse-frequency class-weighted cross-entropy loss with light augmentation.
- `oversampling` — Balanced batch sampling via `WeightedRandomSampler` with unweighted loss and light augmentation.
- `oversampling_targeted_aug` — Balanced sampling paired with stronger augmentation (partial cropping 0.60–1.0, ±15° rotation, color jitter, 25% grayscale, Gaussian blur) applied to minority classes only (≤ 200 training crops).
- `strong_aug_control` — Unweighted loss and standard shuffling with strong augmentation applied uniformly across all 12 classes.

Models are selected using seen-location validation Macro-F1 (`cis_val`) and evaluated across seen locations (`cis_test`), unseen locations (`trans_test`), and 9 shared species on `ena24_ood`.

## Key Results Summary (Mean ± 95% CI across 3 seeds)

| Model / Condition | Seen (`cis_test`) Acc / Macro-F1 | Unseen (`trans_test`) Acc / Macro-F1 | External (`ena24_ood`) Acc / Macro-F1 | External Minority Recall |
| :--- | :---: | :---: | :---: | :---: |
| ResNet-18 `baseline` | **53.93%** / **0.4758** | 25.65% / 0.1509 | 22.21% / 0.1785 | 5.81% |
| ResNet-18 `class_weighted` | 52.64% / 0.4710 | 25.72% / 0.1525 | 21.04% / 0.1799 | **14.19%** |
| ResNet-18 `oversampling` | 52.30% / 0.4724 | 25.03% / 0.1522 | 19.92% / 0.1680 | 6.28% |
| ResNet-18 `oversampling_targeted_aug` | 51.32% / 0.4158 | 25.75% / 0.1514 | 18.96% / 0.1503 | 9.84% |
| ResNet-18 `strong_aug_control` | 50.68% / 0.4293 | 27.22% / 0.1510 | 18.05% / 0.1452 | 7.77% |
| BioCLIP Zero-Shot (`ViT-B/16`) | 8.15% / 0.0587 | 13.11% / 0.0655 | **32.22%** / **0.3060** | 19.78% |
| BioCLIP Linear (`baseline`) | **55.66%** / 0.4098 | **29.85%** / 0.1505 | 17.98% / 0.1645 | 16.73% |
| BioCLIP Linear (`class_weighted`) | 51.83% / 0.4175 | 23.10% / 0.1400 | 22.17% / 0.1973 | **36.58%** |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt


```

Training and embedding extraction run automatically on Apple Silicon (`mps`), NVIDIA (`cuda`), or `cpu`.

## Reproducing the Experiments

1. **Smoke test** (verifies the pipeline on synthetic data without downloading datasets):
   ```bash
   PYTHONPATH=. python scripts/smoke_test.py
   ```

2. **Prepare CCT-20 and ENA24 subsets** (crops bounding boxes to 224×224, enforces location-disjoint splits, and aligns shared classes):
   ```bash
   PYTHONPATH=. python scripts/prepare_cct20.py
   PYTHONPATH=. python scripts/prepare_ena24.py
   ```

3. **Train ResNet-18 conditions and aggregate metrics:**
   ```bash
   PYTHONPATH=. python scripts/run_experiments.py --config configs/experiment_config.yaml
   PYTHONPATH=. python scripts/aggregate_results.py --config configs/experiment_config.yaml
   ```

4. **Run BioCLIP zero-shot and linear probe comparison:**
   ```bash
   PYTHONPATH=. python scripts/run_bioclip_experiment.py
   ```

## Repository Layout

- `configs/experiment_config.yaml` — Hyperparameters, paths, and random seeds (`42`, `123`, `456`).
- `scripts/` — Dataset preprocessing, multi-seed experiment runner, result aggregation, and BioCLIP evaluation.
- `src/` — Dataset loader with class-conditional augmentation (`dataset.py`), transforms (`transforms.py`), model builder (`models.py`), metrics with OOD logit masking (`metrics.py`), and training loop (`train.py`).
- `outputs/reports/` & `outputs/bioclip_comparison/` — Aggregated summary tables and plots.

## References & Acknowledgments

- **Reference Framework:** Experimental design inspired by Liu & Burghardt (2026), *Benchmarking NACTI Species Recognition in Long-Tailed Regimes* ([ZehuaLiuY/Species-Classification](https://github.com/ZehuaLiuY/Species-Classification)). This repository implements a custom modular PyTorch pipeline adding a 5-condition ablation switchboard, class-conditional bounding-box augmentation routing, cross-dataset logit masking for partial taxonomy overlap, and a BioCLIP comparison.
- **Datasets:** Caltech Camera Traps (Beery et al., ECCV 2018) and Eastern North America 24 (ENA24), obtained via [LILA BC](https://lila.science/).
- **Foundation Model:** BioCLIP (`hf-hub:imageomics/bioclip`; Stevens et al., CVPR 2024).