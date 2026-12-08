from pathlib import Path
from typing import Callable, Dict, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler


class CameraTrapDataset(Dataset):
    """
    Dataset for pre-cropped 224x224 camera-trap animal images.
    Supports class-conditional augmentation for condition (c): oversampling_targeted_aug.
    """

    def __init__(
        self,
        csv_path: str,
        light_transform: Callable,
        strong_transform: Optional[Callable] = None,
        minority_class_ids: Optional[Set[int]] = None,
        aug_mode: str = "light_all",  # "light_all", "strong_all", "targeted_minority"
    ):
        self.df = pd.read_csv(csv_path)
        self.light_transform = light_transform
        self.strong_transform = strong_transform or light_transform
        self.minority_class_ids = set(minority_class_ids or [])
        self.aug_mode = aug_mode

        if "crop_path" not in self.df.columns or "class_id" not in self.df.columns:
            raise ValueError(f"CSV {csv_path} must contain 'crop_path' and 'class_id' columns.")

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = Path(row["crop_path"])
        label = int(row["class_id"])

        with Image.open(img_path) as img:
            img = img.convert("RGB")

        if self.aug_mode == "strong_all":
            tensor = self.strong_transform(img)
        elif self.aug_mode == "targeted_minority":
            if label in self.minority_class_ids:
                tensor = self.strong_transform(img)
            else:
                tensor = self.light_transform(img)
        else:
            tensor = self.light_transform(img)

        return tensor, label


def build_oversampler(df: pd.DataFrame, seed: int) -> WeightedRandomSampler:
    """
    Build a WeightedRandomSampler that samples each class with equal expected frequency
    while keeping the total number of samples per epoch equal to len(df).
    """
    class_counts = df["class_id"].value_counts().to_dict()
    sample_weights = [1.0 / class_counts[int(c)] for c in df["class_id"]]
    weights_tensor = torch.DoubleTensor(sample_weights)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=weights_tensor,
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )


def compute_class_weights(
    df: pd.DataFrame, num_classes: int, power: float = 1.0
) -> torch.Tensor:
    """
    Compute inverse-frequency class weights normalized so their mean equals 1.0.
    w_c = (1 / n_c)^power, then normalized.
    """
    counts = np.zeros(num_classes, dtype=np.float64)
    vc = df["class_id"].value_counts()
    for cls_id, cnt in vc.items():
        counts[int(cls_id)] = float(cnt)

    if np.any(counts == 0):
        raise ValueError(f"Found classes with 0 training samples: {np.where(counts == 0)[0]}")

    inv_freq = (1.0 / counts) ** power
    weights = inv_freq / inv_freq.mean()
    return torch.tensor(weights, dtype=torch.float32)
