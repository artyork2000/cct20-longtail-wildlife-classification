"""
End-to-end synthetic smoke test (runs in ~30 seconds on CPU/MPS).
Generates a tiny imbalanced dummy dataset (6 classes: 2 common, 4 minority)
and runs all 5 conditions for 2 epochs across 2 seeds + aggregation,
so you can verify the full pipeline before downloading CCT-20 / ENA24.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.train import train_one_run
from src.utils import save_json


def create_synthetic_dataset(root: Path) -> Path:
    meta_dir = root / "metadata"
    crop_dir = root / "crops"
    meta_dir.mkdir(parents=True, exist_ok=True)
    crop_dir.mkdir(parents=True, exist_ok=True)

    class_names = ["coyote", "deer", "bobcat", "raccoon", "opossum", "fox"]
    # Imbalanced training counts: 2 common, 4 minority
    train_counts = [40, 36, 8, 6, 6, 4]
    rng = np.random.default_rng(42)

    def make_split(split_name: str, counts: list):
        rows = []
        for cid, cnt in enumerate(counts):
            for i in range(cnt):
                # Distinct color bias per class so model can learn something even in 2 epochs
                base_color = np.array([(cid * 40) % 255, (cid * 75 + 50) % 255, (cid * 110 + 90) % 255])
                noise = rng.integers(-30, 30, size=(64, 64, 3))
                arr = np.clip(base_color + noise, 0, 255).astype(np.uint8)
                p = crop_dir / f"{split_name}_c{cid}_{i}.jpg"
                Image.fromarray(arr).save(p)
                rows.append({"crop_path": str(p), "class_id": cid, "species": class_names[cid]})
        pd.DataFrame(rows).to_csv(meta_dir / f"{split_name}.csv", index=False)

    make_split("train", train_counts)
    make_split("cis_val", [6] * 6)
    make_split("trans_val", [6] * 6)
    make_split("cis_test", [8] * 6)
    make_split("trans_test", [8] * 6)
    make_split("ena24_test", [8, 8, 8, 8, 0, 0])  # 4 shared classes

    save_json(
        {
            "class_names": class_names,
            "species_to_id": {n: i for i, n in enumerate(class_names)},
            "train_counts": dict(zip(class_names, train_counts)),
            "minority_threshold": 15,
            "common_class_ids": [0, 1],
            "minority_class_ids": [2, 3, 4, 5],
        },
        str(meta_dir / "class_info.json"),
    )
    save_json(
        {"shared_class_ids": [0, 1, 2, 3], "shared_class_names": class_names[:4]},
        str(meta_dir / "ena24_shared_classes.json"),
    )
    return meta_dir


def main():
    tmp_root = Path("smoke_test_tmp")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)

    meta_dir = create_synthetic_dataset(tmp_root / "data")
    out_dir = tmp_root / "outputs"

    cfg = {
        "experiment": {"name": "smoke", "seeds": [42, 123], "output_dir": str(out_dir)},
        "model": {"backbone": "resnet18", "pretrained": False, "dropout": 0.0},
        "data": {"metadata_dir": str(meta_dir), "image_size": 64, "num_workers": 0, "batch_size": 16},
        "training": {
            "epochs": 2,
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "scheduler": "cosine",
            "early_stopping_patience": 2,
            "selection_metric": "macro_f1",
            "class_weight_power": 1.0,
        },
        "conditions": [
            "baseline",
            "class_weighted",
            "oversampling",
            "oversampling_targeted_aug",
            "strong_aug_control",
        ],
    }

    for cond in cfg["conditions"]:
        for seed in cfg["experiment"]["seeds"]:
            train_one_run(cfg, condition=cond, seed=seed)

    print("\n[SUCCESS] All 5 conditions x 2 seeds passed end-to-end smoke test!")


if __name__ == "__main__":
    main()
