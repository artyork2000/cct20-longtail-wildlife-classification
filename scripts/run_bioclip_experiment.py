import copy
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy import stats
from torch.utils.data import DataLoader, Dataset, TensorDataset

# Allow importing from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import compute_class_weights
from src.metrics import compute_classification_metrics
from src.utils import get_device, load_config, load_json, save_json, seed_everything

MODEL_ID = "hf-hub:imageomics/bioclip"

# Clear common-name prompts for camera-trap zero-shot classification
SPECIES_PROMPTS = {
    "bird": "a camera trap photo of a wild bird",
    "bobcat": "a camera trap photo of a bobcat",
    "cat": "a camera trap photo of a domestic cat",
    "coyote": "a camera trap photo of a coyote",
    "deer": "a camera trap photo of a deer",
    "dog": "a camera trap photo of a dog",
    "opossum": "a camera trap photo of an opossum",
    "rabbit": "a camera trap photo of a rabbit",
    "raccoon": "a camera trap photo of a raccoon",
    "rodent": "a camera trap photo of a rodent, mouse, or rat",
    "skunk": "a camera trap photo of a skunk",
    "squirrel": "a camera trap photo of a squirrel",
}


class RawCropDataset(Dataset):
    def __init__(self, csv_path: str, transform):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        with Image.open(row["crop_path"]) as img:
            img = img.convert("RGB")
        return self.transform(img), int(row["class_id"])


@torch.no_grad()
def extract_embeddings(
    model: nn.Module, csv_path: str, preprocess, device: torch.device, batch_size: int = 128
) -> Tuple[torch.Tensor, torch.Tensor]:
    ds = RawCropDataset(csv_path, preprocess)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    all_feats, all_labels = [], []
    model.eval()
    for images, labels in loader:
        images = images.to(device)
        feats = model.encode_image(images)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_feats.append(feats.cpu())
        all_labels.append(labels)
    return torch.cat(all_feats, dim=0), torch.cat(all_labels, dim=0)


@torch.no_grad()
def evaluate_zero_shot(
    model: nn.Module,
    tokenizer,
    splits: Dict[str, Tuple[torch.Tensor, torch.Tensor, Optional[List[int]]]],
    class_names: List[str],
    common_ids: List[int],
    minority_ids: List[int],
    device: torch.device,
) -> Dict:
    prompts = [SPECIES_PROMPTS.get(c, f"a camera trap photo of a {c}") for c in class_names]
    tokens = tokenizer(prompts).to(device)
    model.eval()
    text_feats = model.encode_text(tokens)
    text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
    logit_scale = model.logit_scale.exp()

    results = {}
    for split_name, (img_feats, y_true_t, allowed_ids) in splits.items():
        logits = logit_scale * (img_feats.to(device) @ text_feats.T)
        if allowed_ids is not None:
            mask = torch.full((len(class_names),), float("-inf"), device=device)
            mask[allowed_ids] = 0.0
            logits = logits + mask
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()
        y_true = y_true_t.numpy()
        results[split_name] = compute_classification_metrics(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            common_class_ids=common_ids,
            minority_class_ids=minority_ids,
            active_class_ids=allowed_ids,
        )
    return results


def train_linear_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    train_df: pd.DataFrame,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    test_splits: Dict[str, Tuple[torch.Tensor, torch.Tensor, Optional[List[int]]]],
    class_names: List[str],
    common_ids: List[int],
    minority_ids: List[int],
    use_class_weights: bool,
    seed: int,
    device: torch.device,
) -> Dict:
    seed_everything(seed)
    num_classes = len(class_names)
    embed_dim = train_x.shape[1]

    clf = nn.Linear(embed_dim, num_classes).to(device)
    if use_class_weights:
        weights = compute_class_weights(train_df, num_classes=num_classes, power=1.0).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(clf.parameters(), lr=1e-2, weight_decay=1e-4)
    epochs = 60
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=128, shuffle=True, generator=g)

    best_score = -1.0
    best_state = None

    for _ in range(epochs):
        clf.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(clf(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        clf.eval()
        with torch.no_grad():
            val_preds = torch.argmax(clf(val_x.to(device)), dim=1).cpu().numpy()
        val_metrics = compute_classification_metrics(
            y_true=val_y.numpy(),
            y_pred=val_preds,
            class_names=class_names,
            common_class_ids=common_ids,
            minority_class_ids=minority_ids,
        )
        if val_metrics["macro_f1"] > best_score:
            best_score = val_metrics["macro_f1"]
            best_state = copy.deepcopy(clf.state_dict())

    clf.load_state_dict(best_state)
    clf.eval()

    run_metrics = {}
    with torch.no_grad():
        for split_name, (tx, ty, allowed_ids) in test_splits.items():
            logits = clf(tx.to(device))
            if allowed_ids is not None:
                mask = torch.full((num_classes,), float("-inf"), device=device)
                mask[allowed_ids] = 0.0
                logits = logits + mask
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            run_metrics[split_name] = compute_classification_metrics(
                y_true=ty.numpy(),
                y_pred=preds,
                class_names=class_names,
                common_class_ids=common_ids,
                minority_class_ids=minority_ids,
                active_class_ids=allowed_ids,
            )
    return run_metrics


def main():
    config = load_config("configs/experiment_config.yaml")
    device = get_device()
    meta_dir = Path(config["data"]["metadata_dir"])
    class_info = load_json(str(meta_dir / "class_info.json"))
    class_names = class_info["class_names"]
    common_ids = class_info["common_class_ids"]
    minority_ids = class_info["minority_class_ids"]
    seeds = config["experiment"]["seeds"]

    print(f"Loading BioCLIP ({MODEL_ID}) on {device}...")
    model, _, preprocess_val = open_clip.create_model_and_transforms(MODEL_ID)
    tokenizer = open_clip.get_tokenizer(MODEL_ID)
    model = model.to(device)

    print("Extracting BioCLIP embeddings for train, val, and test splits (runs once)...")
    train_x, train_y = extract_embeddings(model, str(meta_dir / "train.csv"), preprocess_val, device)
    val_x, val_y = extract_embeddings(model, str(meta_dir / "cis_val.csv"), preprocess_val, device)
    cis_x, cis_y = extract_embeddings(model, str(meta_dir / "cis_test.csv"), preprocess_val, device)
    trans_x, trans_y = extract_embeddings(model, str(meta_dir / "trans_test.csv"), preprocess_val, device)
    ena_x, ena_y = extract_embeddings(model, str(meta_dir / "ena24_test.csv"), preprocess_val, device)
    ena_shared = load_json(str(meta_dir / "ena24_shared_classes.json"))["shared_class_ids"]

    test_splits = {
        "seen_test": (cis_x, cis_y, None),
        "unseen_test": (trans_x, trans_y, None),
        "ena24_ood": (ena_x, ena_y, ena_shared),
    }

    # 1. Zero-shot evaluation
    zs_results = evaluate_zero_shot(
        model, tokenizer, test_splits, class_names, common_ids, minority_ids, device
    )

    # 2. 3-Seed Linear Probe (baseline vs class_weighted)
    train_df = pd.read_csv(meta_dir / "train.csv")
    probe_results = {"bioclip_linear_baseline": [], "bioclip_linear_weighted": []}
    for seed in seeds:
        probe_results["bioclip_linear_baseline"].append(
            train_linear_probe(
                train_x, train_y, train_df, val_x, val_y, test_splits,
                class_names, common_ids, minority_ids, use_class_weights=False, seed=seed, device=device
            )
        )
        probe_results["bioclip_linear_weighted"].append(
            train_linear_probe(
                train_x, train_y, train_df, val_x, val_y, test_splits,
                class_names, common_ids, minority_ids, use_class_weights=True, seed=seed, device=device
            )
        )

    out_dir = Path("outputs/bioclip_comparison")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({"zero_shot": zs_results, "linear_probe_runs": probe_results}, str(out_dir / "bioclip_results.json"))

    # Print clean comparison summary
    metrics_to_show = [
        ("overall_accuracy", "Acc (%)"),
        ("macro_f1", "Macro-F1"),
        ("balanced_accuracy", "Bal-Acc (%)"),
        ("common_mean_recall", "Common Rec (%)"),
        ("minority_mean_recall", "Minority Rec (%)"),
    ]

    rows = []
    for split in ["seen_test", "unseen_test", "ena24_ood"]:
        zs_row = {"Split": split, "Method": "bioclip_zero_shot"}
        for m_key, m_label in metrics_to_show:
            val = zs_results[split][m_key]
            zs_row[m_label] = f"{val*100:.2f}" if "(%)" in m_label else f"{val:.4f}"
        rows.append(zs_row)

        for cond_name, runs in probe_results.items():
            row = {"Split": split, "Method": cond_name}
            for m_key, m_label in metrics_to_show:
                vals = np.array([r[split][m_key] for r in runs])
                mean = vals.mean()
                ci = stats.t.ppf(0.975, df=len(vals)-1) * vals.std(ddof=1) / np.sqrt(len(vals))
                if "(%)" in m_label:
                    row[m_label] = f"{mean*100:.2f} ± {ci*100:.2f}"
                else:
                    row[m_label] = f"{mean:.4f} ± {ci:.4f}"
            rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(out_dir / "bioclip_summary.csv", index=False)
    print("\n=== BioCLIP Comparison Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()