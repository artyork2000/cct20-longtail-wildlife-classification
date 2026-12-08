"""
Prepare Caltech Camera Traps (CCT-20) dataset:
1. Load official CCT-20 split annotations (train, cis_val, cis_test, trans_val, trans_test)
   and bounding box JSON.
2. Keep animal classes only (drop 'empty' and 'car').
3. Inspect rare classes (e.g., 'badger', 'fox') and optionally drop classes with too few test images.
4. Verify no sequence (seq_id) leaks across splits; regroup by seq_id if leakage is detected.
5. Crop each animal using its bounding box and resize to 224x224.
6. Cap common classes in the TRAINING split only (keeping 100% of minority images) for laptop feasibility.
7. Save train.csv, cis_val.csv, cis_test.csv, trans_val.csv, trans_test.csv, and class_info.json.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.utils import load_json, save_json

NON_ANIMAL_CLASSES = {"empty", "car", "vehicle", "human", "person"}


def load_cct20_splits(ann_dir: Path) -> pd.DataFrame:
    """Load standard ECCV 2018 CCT-20 split JSONs into a unified DataFrame."""
    split_files = {
        "train": "train_annotations.json",
        "cis_val": "cis_val_annotations.json",
        "cis_test": "cis_test_annotations.json",
        "trans_val": "trans_val_annotations.json",
        "trans_test": "trans_test_annotations.json",
    }

    rows = []
    for split_name, fname in split_files.items():
        fpath = ann_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Expected CCT-20 split file {fpath}. Download eccv_18_annotation_files from LILA BC."
            )
        data = load_json(str(fpath))
        cat_map = {c["id"]: c["name"].strip().lower() for c in data["categories"]}
        img_map = {img["id"]: img for img in data["images"]}

        for ann in data["annotations"]:
            img_info = img_map.get(ann["image_id"])
            if img_info is None:
                continue
            cat_name = cat_map.get(ann["category_id"], "unknown")
            rows.append({
                "split": split_name,
                "image_id": ann["image_id"],
                "file_name": img_info["file_name"],
                "location": str(img_info.get("location", "unknown")),
                "seq_id": str(img_info.get("seq_id", img_info["id"])),
                "species": cat_name,
                "bbox": ann.get("bbox", None),
            })

    return pd.DataFrame(rows)


def attach_external_bboxes(df: pd.DataFrame, bbox_json_path: Path) -> pd.DataFrame:
    """Attach bounding boxes from caltech_bboxes_20200316.json if not present in split JSONs."""
    if bbox_json_path is None or not bbox_json_path.exists():
        return df

    bbox_data = load_json(str(bbox_json_path))
    # Map image_id -> list of animal bboxes (pick largest area if multiple)
    img_to_bbox: Dict[str, List[float]] = {}
    for ann in bbox_data.get("annotations", []):
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        img_id = ann["image_id"]
        area = bbox[2] * bbox[3]
        if img_id not in img_to_bbox or area > (img_to_bbox[img_id][2] * img_to_bbox[img_id][3]):
            img_to_bbox[img_id] = bbox

    def resolve_bbox(row):
        if isinstance(row["bbox"], list) and len(row["bbox"]) == 4:
            return row["bbox"]
        return img_to_bbox.get(row["image_id"], None)

    df["bbox"] = df.apply(resolve_bbox, axis=1)
    return df


def verify_and_fix_sequence_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check if any seq_id appears in more than one split.
    If leakage is detected, assign the entire sequence to a single split (prioritizing test > val > train
    within the same location group) so frames of one burst never cross splits.
    """
    seq_splits = df.groupby("seq_id")["split"].nunique()
    leaked_seqs = seq_splits[seq_splits > 1].index.tolist()

    if not leaked_seqs:
        print("[OK] Sequence check passed: 0 sequences cross split boundaries.")
        return df

    print(f"[WARNING] Found {len(leaked_seqs)} sequences spanning multiple splits. Regrouping by seq_id...")
    # Priority ensures we never leak test/val frames into train
    priority = {"trans_test": 5, "cis_test": 4, "trans_val": 3, "cis_val": 2, "train": 1}

    df = df.copy()
    for seq_id in leaked_seqs:
        sub = df[df["seq_id"] == seq_id]
        # Pick the highest-priority split present in this sequence
        chosen_split = max(sub["split"].unique(), key=lambda s: priority.get(s, 0))
        df.loc[df["seq_id"] == seq_id, "split"] = chosen_split

    assert (df.groupby("seq_id")["split"].nunique() == 1).all(), "Sequence leakage still present!"
    print("[OK] Regrouped leaked sequences cleanly.")
    return df


def cap_training_classes_by_sequence(
    train_df: pd.DataFrame, max_per_class: int, seed: int = 42
) -> pd.DataFrame:
    """
    Cap common classes in the training set at ~max_per_class images while keeping
    100% of minority class images and sampling whole sequences together.
    """
    rng = np.random.default_rng(seed)
    kept_parts = []

    for species, grp in train_df.groupby("species"):
        if len(grp) <= max_per_class:
            kept_parts.append(grp)
            continue

        # Sample whole sequences until we reach max_per_class
        seq_ids = grp["seq_id"].unique().copy()
        rng.shuffle(seq_ids)
        selected_seqs = []
        count = 0
        seq_counts = grp.groupby("seq_id").size().to_dict()
        for sid in seq_ids:
            if count >= max_per_class:
                break
            selected_seqs.append(sid)
            count += seq_counts[sid]

        capped = grp[grp["seq_id"].isin(selected_seqs)].iloc[:max_per_class]
        kept_parts.append(capped)

    return pd.concat(kept_parts, ignore_index=True)


def crop_and_save_images(
    df: pd.DataFrame,
    raw_img_dir: Path,
    out_crop_dir: Path,
    image_size: int = 224,
    pad_ratio: float = 0.05,
) -> pd.DataFrame:
    """Crop animal bounding boxes, resize to image_size x image_size, and save as JPEG."""
    out_crop_dir.mkdir(parents=True, exist_ok=True)
    valid_rows = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Cropping CCT-20"):
        src_path = raw_img_dir / row["file_name"]
        if not src_path.exists():
            continue

        bbox = row["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        x, y, w, h = bbox
        if w <= 1 or h <= 1:
            continue

        dst_name = f"{row['split']}_{row['image_id']}_{idx}.jpg".replace("/", "_")
        dst_path = out_crop_dir / dst_name

        if not dst_path.exists():
            try:
                with Image.open(src_path) as img:
                    img = img.convert("RGB")
                    img_w, img_h = img.size
                    pad_x, pad_y = w * pad_ratio, h * pad_ratio
                    left = max(0, int(x - pad_x))
                    top = max(0, int(y - pad_y))
                    right = min(img_w, int(x + w + pad_x))
                    bottom = min(img_h, int(y + h + pad_y))
                    if right <= left or bottom <= top:
                        continue
                    crop = img.crop((left, top, right, bottom)).resize(
                        (image_size, image_size), Image.BILINEAR
                    )
                    crop.save(dst_path, quality=92)
            except Exception:
                continue

        row_dict = row.to_dict()
        row_dict["crop_path"] = str(dst_path)
        valid_rows.append(row_dict)

    return pd.DataFrame(valid_rows)


def main():
    parser = argparse.ArgumentParser(description="Preprocess CCT-20 dataset with bbox crops & sequence checks.")
    parser.add_argument("--ann_dir", type=str, required=True, help="Directory with ECCV-18 CCT-20 split JSONs.")
    parser.add_argument("--bbox_json", type=str, default=None, help="Path to caltech_bboxes_20200316.json.")
    parser.add_argument("--raw_img_dir", type=str, required=True, help="Directory with raw CCT-20 images.")
    parser.add_argument("--out_dir", type=str, default="data/processed", help="Output root directory.")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--max_train_per_class", type=int, default=2500)
    parser.add_argument("--minority_threshold", type=int, default=500)
    parser.add_argument("--min_test_samples", type=int, default=10, help="Min samples in cis_test+trans_test to keep class.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    meta_dir = out_dir / "metadata"
    crop_dir = out_dir / "crops" / "cct20"
    meta_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading CCT-20 annotations...")
    df = load_cct20_splits(Path(args.ann_dir))
    df = attach_external_bboxes(df, Path(args.bbox_json) if args.bbox_json else None)

    print("2. Filtering out non-animal classes (empty, car, etc.)...")
    df = df[~df["species"].isin(NON_ANIMAL_CLASSES)].copy()
    df = df[df["bbox"].notna()].copy()

    print("3. Verifying sequence integrity across splits...")
    df = verify_and_fix_sequence_leakage(df)

    print("4. Checking per-class test counts (including badger and fox)...")
    test_df = df[df["split"].isin(["cis_test", "trans_test"])]
    test_counts = test_df["species"].value_counts().to_dict()
    kept_species = []
    dropped_species = []
    for sp in sorted(df["species"].unique()):
        cnt = test_counts.get(sp, 0)
        if cnt < args.min_test_samples:
            dropped_species.append((sp, cnt))
        else:
            kept_species.append(sp)

    print(f"   Kept species ({len(kept_species)}): {kept_species}")
    if dropped_species:
        print(f"   Dropped species with < {args.min_test_samples} test images: {dropped_species}")
    df = df[df["species"].isin(kept_species)].copy()

    print("5. Capping common classes in training split only...")
    train_df = cap_training_classes_by_sequence(
        df[df["split"] == "train"], max_per_class=args.max_train_per_class, seed=args.seed
    )
    other_df = df[df["split"] != "train"]
    df = pd.concat([train_df, other_df], ignore_index=True)

    # Map species -> deterministic sorted class_id
    class_names = sorted(df["species"].unique())
    species_to_id = {name: i for i, name in enumerate(class_names)}
    df["class_id"] = df["species"].map(species_to_id)

    print("6. Cropping and resizing animal bounding boxes to 224x224...")
    df = crop_and_save_images(df, Path(args.raw_img_dir), crop_dir, image_size=args.image_size)

    # Save split CSVs
    for split_name in ["train", "cis_val", "cis_test", "trans_val", "trans_test"]:
        split_df = df[df["split"] == split_name].reset_index(drop=True)
        split_df.to_csv(meta_dir / f"{split_name}.csv", index=False)
        print(f"   Saved {split_name}.csv ({len(split_df)} images)")

    # Determine common vs minority classes from final training counts
    train_counts = df[df["split"] == "train"]["class_id"].value_counts().to_dict()
    common_ids = [cid for cid in range(len(class_names)) if train_counts.get(cid, 0) > args.minority_threshold]
    minority_ids = [cid for cid in range(len(class_names)) if train_counts.get(cid, 0) <= args.minority_threshold]

    class_info = {
        "class_names": class_names,
        "species_to_id": species_to_id,
        "train_counts": {class_names[cid]: int(train_counts.get(cid, 0)) for cid in range(len(class_names))},
        "minority_threshold": args.minority_threshold,
        "common_class_ids": common_ids,
        "minority_class_ids": minority_ids,
        "common_class_names": [class_names[c] for c in common_ids],
        "minority_class_names": [class_names[c] for c in minority_ids],
        "dropped_species": dropped_species,
    }
    save_json(class_info, str(meta_dir / "class_info.json"))
    print(f"Done! Common classes: {class_info['common_class_names']}")
    print(f"Minority classes: {class_info['minority_class_names']}")


if __name__ == "__main__":
    main()
