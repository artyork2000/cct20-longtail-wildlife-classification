import argparse
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import CameraTrapDataset, build_oversampler, compute_class_weights
from src.metrics import compute_classification_metrics
from src.models import build_model
from src.transforms import (
    get_eval_transform,
    get_light_train_transform,
    get_strong_train_transform,
)
from src.utils import get_device, load_config, load_json, save_json, seed_everything


CONDITION_SETTINGS = {
    "baseline": {"use_class_weights": False, "use_oversampling": False, "aug_mode": "light_all"},
    "class_weighted": {"use_class_weights": True, "use_oversampling": False, "aug_mode": "light_all"},
    "oversampling": {"use_class_weights": False, "use_oversampling": True, "aug_mode": "light_all"},
    "oversampling_targeted_aug": {"use_class_weights": False, "use_oversampling": True, "aug_mode": "targeted_minority"},
    "strong_aug_control": {"use_class_weights": False, "use_oversampling": False, "aug_mode": "strong_all"},
}


def worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list,
    common_class_ids: list,
    minority_class_ids: list,
    allowed_class_ids: list = None,
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    """
    Evaluate a model on a DataLoader.
    If allowed_class_ids is provided (e.g., for ENA24 shared classes), logits for
    unshared classes are masked to -inf so predictions stay within shared taxonomy.
    """
    model.eval()
    all_preds = []
    all_targets = []

    mask = None
    if allowed_class_ids is not None:
        mask = torch.full((len(class_names),), float("-inf"), device=device)
        mask[allowed_class_ids] = 0.0

    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        if mask is not None:
            logits = logits + mask
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(targets.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
        common_class_ids=common_class_ids,
        minority_class_ids=minority_class_ids,
        active_class_ids=allowed_class_ids,
    )
    return metrics, y_true, y_pred


def train_one_run(config: Dict, condition: str, seed: int) -> Dict:
    if condition not in CONDITION_SETTINGS:
        raise ValueError(f"Unknown condition '{condition}'. Valid: {list(CONDITION_SETTINGS.keys())}")

    seed_everything(seed)
    device = get_device()
    settings = CONDITION_SETTINGS[condition]

    meta_dir = Path(config["data"]["metadata_dir"])
    class_info = load_json(str(meta_dir / "class_info.json"))
    class_names = class_info["class_names"]
    num_classes = len(class_names)
    common_ids = class_info["common_class_ids"]
    minority_ids = class_info["minority_class_ids"]

    img_size = config["data"]["image_size"]
    batch_size = config["data"]["batch_size"]
    num_workers = config["data"]["num_workers"]

    light_tf = get_light_train_transform(img_size)
    strong_tf = get_strong_train_transform(img_size)
    eval_tf = get_eval_transform(img_size)

    train_csv = str(meta_dir / "train.csv")
    cis_val_csv = str(meta_dir / "cis_val.csv")
    trans_val_csv = str(meta_dir / "trans_val.csv")

    train_ds = CameraTrapDataset(
        csv_path=train_csv,
        light_transform=light_tf,
        strong_transform=strong_tf,
        minority_class_ids=set(minority_ids),
        aug_mode=settings["aug_mode"],
    )
    cis_val_ds = CameraTrapDataset(csv_path=cis_val_csv, light_transform=eval_tf, aug_mode="light_all")
    trans_val_ds = CameraTrapDataset(csv_path=trans_val_csv, light_transform=eval_tf, aug_mode="light_all")

    g = torch.Generator()
    g.manual_seed(seed)

    if settings["use_oversampling"]:
        sampler = build_oversampler(train_ds.df, seed=seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            worker_init_fn=worker_init_fn,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            worker_init_fn=worker_init_fn,
            generator=g,
        )

    cis_val_loader = DataLoader(cis_val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    trans_val_loader = DataLoader(trans_val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(
        backbone=config["model"]["backbone"],
        num_classes=num_classes,
        pretrained=config["model"]["pretrained"],
        dropout=config["model"].get("dropout", 0.0),
    ).to(device)

    if settings["use_class_weights"]:
        weights = compute_class_weights(
            train_ds.df, num_classes=num_classes, power=config["training"].get("class_weight_power", 1.0)
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    epochs = config["training"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    run_dir = Path(config["experiment"]["output_dir"]) / condition / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = run_dir / "best_model.pt"

    selection_metric = config["training"].get("selection_metric", "macro_f1")
    patience = config["training"].get("early_stopping_patience", 6)

    best_score = -1.0
    epochs_no_improve = 0
    history = []

    print(f"\n=== Training condition='{condition}' | seed={seed} | device={device} ===")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_samples = 0

        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            n_samples += images.size(0)

        scheduler.step()
        train_loss = running_loss / max(n_samples, 1)

        cis_val_metrics, _, _ = evaluate_loader(
            model, cis_val_loader, device, class_names, common_ids, minority_ids
        )
        trans_val_metrics, _, _ = evaluate_loader(
            model, trans_val_loader, device, class_names, common_ids, minority_ids
        )

        val_score = cis_val_metrics[selection_metric]
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:02d}/{epochs} ({elapsed:.1f}s) | "
            f"Loss: {train_loss:.4f} | "
            f"CIS Val {selection_metric}: {val_score:.4f} | "
            f"TRANS Val {selection_metric}: {trans_val_metrics[selection_metric]:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "cis_val": cis_val_metrics,
            "trans_val": trans_val_metrics,
        })

        if val_score > best_score:
            best_score = val_score
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_val_score": best_score,
                    "condition": condition,
                    "seed": seed,
                    "backbone": config["model"]["backbone"],
                    "num_classes": num_classes,
                },
                best_ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs).")
                break

    save_json(history, str(run_dir / "train_history.json"))

    # Reload best checkpoint and evaluate on all test splits
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    test_results = {"condition": condition, "seed": seed, "best_epoch": ckpt["epoch"]}
    eval_splits = {
        "seen_test": (meta_dir / "cis_test.csv", None),
        "unseen_test": (meta_dir / "trans_test.csv", None),
    }

    ena24_csv = meta_dir / "ena24_test.csv"
    ena24_info_path = meta_dir / "ena24_shared_classes.json"
    if ena24_csv.exists() and ena24_info_path.exists():
        ena24_info = load_json(str(ena24_info_path))
        eval_splits["ena24_ood"] = (ena24_csv, ena24_info["shared_class_ids"])

    mct_csv = meta_dir / "mct_test.csv"
    mct_info_path = meta_dir / "mct_shared_classes.json"
    if mct_csv.exists() and mct_info_path.exists():
        mct_info = load_json(str(mct_info_path))
        eval_splits["mct_ood"] = (mct_csv, mct_info["shared_class_ids"])

    for split_name, (csv_path, allowed_ids) in eval_splits.items():
        if not csv_path.exists():
            continue
        ds = CameraTrapDataset(csv_path=str(csv_path), light_transform=eval_tf, aug_mode="light_all")
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        metrics, y_true, y_pred = evaluate_loader(
            model, loader, device, class_names, common_ids, minority_ids, allowed_class_ids=allowed_ids
        )
        test_results[split_name] = metrics
        pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).to_csv(
            run_dir / f"preds_{split_name}.csv", index=False
        )
        print(
            f"  [{split_name}] Acc: {metrics['overall_accuracy']:.4f} | "
            f"Macro-F1: {metrics['macro_f1']:.4f} | "
            f"Bal-Acc: {metrics['balanced_accuracy']:.4f}"
        )

    save_json(test_results, str(run_dir / "test_results.json"))
    return test_results


def main():
    parser = argparse.ArgumentParser(description="Train one condition/seed run.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.yaml")
    parser.add_argument("--condition", type=str, required=True, choices=list(CONDITION_SETTINGS.keys()))
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    train_one_run(config, args.condition, args.seed)


if __name__ == "__main__":
    main()
