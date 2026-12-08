from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    common_class_ids: Optional[List[int]] = None,
    minority_class_ids: Optional[List[int]] = None,
    active_class_ids: Optional[List[int]] = None,
) -> Dict:
    """
    Compute overall accuracy, macro-F1, balanced accuracy, per-class recall,
    and group-level recall/F1 for common vs minority species.
    """
    if active_class_ids is None:
        labels = list(range(len(class_names)))
    else:
        labels = sorted(active_class_ids)

    overall_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    per_class_rec_arr = recall_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class_f1_arr = f1_score(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    per_class_recall = {}
    per_class_f1 = {}
    for idx, cls_id in enumerate(labels):
        name = class_names[cls_id]
        per_class_recall[name] = float(per_class_rec_arr[idx])
        per_class_f1[name] = float(per_class_f1_arr[idx])

    result = {
        "overall_accuracy": overall_acc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
    }

    if common_class_ids is not None:
        active_common = [c for c in common_class_ids if c in labels]
        if active_common:
            result["common_mean_recall"] = float(
                np.mean([per_class_recall[class_names[c]] for c in active_common])
            )
            result["common_mean_f1"] = float(
                np.mean([per_class_f1[class_names[c]] for c in active_common])
            )

    if minority_class_ids is not None:
        active_minority = [c for c in minority_class_ids if c in labels]
        if active_minority:
            result["minority_mean_recall"] = float(
                np.mean([per_class_recall[class_names[c]] for c in active_minority])
            )
            result["minority_mean_f1"] = float(
                np.mean([per_class_f1[class_names[c]] for c in active_minority])
            )

    return result
