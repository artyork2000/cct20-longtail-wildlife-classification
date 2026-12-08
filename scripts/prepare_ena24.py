"""
Prepare ENA24 external OOD test set using ONLY species shared with CCT-20.
Crops bounding boxes, resizes to 224x224, maps labels to CCT-20 class IDs,
and saves ena24_test.csv + ena24_shared_classes.json.
"""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.utils import load_json, save_json

# Maps lowercase ENA24 category names -> canonical CCT-20 species names
ENA24_TO_CCT20_MAP = {
    "bird": "bird",
    "bobcat": "bobcat",
    "cat": "cat",
    "domestic cat": "cat",
    "coyote": "coyote",
    "white-tailed deer": "deer",
    "deer": "deer",
    "domestic dog": "dog",
    "dog": "dog",
    "red fox": "fox",
    "gray fox": "fox",
    "grey fox": "fox",
    "fox": "fox",
    "virginia opossum": "opossum",
    "opossum": "opossum",
    "eastern cottontail": "rabbit",
    "cottontail": "rabbit",
    "rabbit": "rabbit",
    "raccoon": "raccoon",
    "striped skunk": "skunk",
    "skunk": "skunk",
    "eastern gray squirrel": "squirrel",
    "eastern fox squirrel": "squirrel",
    "squirrel": "squirrel",
}


def main():
    parser = argparse.ArgumentParser(description="Prepare ENA24 OOD evaluation set.")
    parser.add_argument("--ena24_json", type=str, required=True, help="Path to ena24.json (LILA BC COCO format).")
    parser.add_argument("--raw_img_dir", type=str, required=True, help="Directory containing ENA24 raw images.")
    parser.add_argument("--meta_dir", type=str, default="data/processed/metadata")
    parser.add_argument("--crop_dir", type=str, default="data/processed/crops/ena24")
    parser.add_argument("--image_size", type=int, default=224)
    args = parser.parse_args()

    meta_dir = Path(args.meta_dir)
    crop_dir = Path(args.crop_dir)
    crop_dir.mkdir(parents=True, exist_ok=True)

    class_info = load_json(str(meta_dir / "class_info.json"))
    species_to_id = class_info["species_to_id"]

    data = load_json(args.ena24_json)
    cat_map = {c["id"]: c["name"].strip().lower() for c in data["categories"]}
    img_map = {img["id"]: img for img in data["images"]}

    rows = []
    for idx, ann in enumerate(tqdm(data["annotations"], desc="Cropping ENA24")):
        ena_name = cat_map.get(ann["category_id"], "")
        cct_name = ENA24_TO_CCT20_MAP.get(ena_name)
        if cct_name is None or cct_name not in species_to_id:
            continue

        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x, y, w, h = bbox
        if w <= 1 or h <= 1:
            continue

        img_info = img_map.get(ann["image_id"])
        if img_info is None:
            continue
        src_path = Path(args.raw_img_dir) / img_info["file_name"]
        if not src_path.exists():
            continue

        dst_path = crop_dir / f"ena24_{ann['image_id']}_{idx}.jpg".replace("/", "_")
        if not dst_path.exists():
            try:
                with Image.open(src_path) as img:
                    img = img.convert("RGB")
                    img_w, img_h = img.size
                    left = max(0, int(x))
                    top = max(0, int(y))
                    right = min(img_w, int(x + w))
                    bottom = min(img_h, int(y + h))
                    if right <= left or bottom <= top:
                        continue
                    img.crop((left, top, right, bottom)).resize(
                        (args.image_size, args.image_size), Image.BILINEAR
                    ).save(dst_path, quality=92)
            except Exception:
                continue

        rows.append({
            "image_id": ann["image_id"],
            "ena_species": ena_name,
            "species": cct_name,
            "class_id": species_to_id[cct_name],
            "crop_path": str(dst_path),
        })

    df = pd.DataFrame(rows)
    df.to_csv(meta_dir / "ena24_test.csv", index=False)

    shared_ids = sorted(df["class_id"].unique().tolist())
    shared_names = [class_info["class_names"][c] for c in shared_ids]
    save_json(
        {"shared_class_ids": shared_ids, "shared_class_names": shared_names, "n_samples": len(df)},
        str(meta_dir / "ena24_shared_classes.json"),
    )
    print(f"Saved ena24_test.csv ({len(df)} images across {len(shared_names)} shared classes: {shared_names})")


if __name__ == "__main__":
    main()
