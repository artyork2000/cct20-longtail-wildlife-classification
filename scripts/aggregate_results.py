"""
Aggregate results across random seeds for all conditions and evaluation splits:
- Computes mean and 95% confidence interval (Student's t-distribution across seeds)
  for overall accuracy, macro-F1, balanced accuracy, common-species mean recall/F1,
  minority-species mean recall/F1, and per-class recall.
- Computes delta (change) in common-species performance relative to baseline.
- Exports summary CSVs and generates comparison charts.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.utils import load_config, load_json


def mean_and_ci95(values: List[float]) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, 0.0
    sem = stats.sem(arr)
    ci95 = float(sem * stats.t.ppf(0.975, df=len(arr) - 1))
    return mean, ci95


def plot_metric_bars(summary_df: pd.DataFrame, split_name: str, out_path: Path) -> None:
    sub = summary_df[summary_df["split"] == split_name]
    if sub.empty:
        return

    metrics = ["overall_accuracy", "macro_f1", "balanced_accuracy", "minority_mean_recall", "common_mean_recall"]
    labels = ["Overall Acc", "Macro-F1", "Balanced Acc", "Minority Recall", "Common Recall"]

    x = np.arange(len(sub))
    width = 0.15
    fig, ax = plt.subplots(figsize=(12, 5))

    for i, (m, lbl) in enumerate(zip(metrics, labels)):
        means = sub[f"{m}_mean"].values
        cis = sub[f"{m}_ci95"].values
        ax.bar(x + (i - 2) * width, means, width, yerr=cis, capsize=3, label=lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(sub["condition"].values, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (Mean ± 95% CI)")
    ax.set_title(f"Long-Tail Wildlife Recognition — {split_name}")
    ax.legend(ncol=3, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Aggregate multi-seed results with 95% CIs.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    out_root = Path(config["experiment"]["output_dir"])
    report_dir = out_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    conditions = config["conditions"]
    seeds = config["experiment"]["seeds"]

    # Collect all available splits
    splits_seen = set()
    raw_records: Dict[str, List[Dict]] = {c: [] for c in conditions}
    for cond in conditions:
        for seed in seeds:
            res_path = out_root / cond / f"seed_{seed}" / "test_results.json"
            if res_path.exists():
                data = load_json(str(res_path))
                raw_records[cond].append(data)
                for k in data.keys():
                    if k not in ("condition", "seed", "best_epoch"):
                        splits_seen.add(k)

    summary_rows = []
    per_class_rows = []

    scalar_metrics = [
        "overall_accuracy",
        "macro_f1",
        "balanced_accuracy",
        "common_mean_recall",
        "common_mean_f1",
        "minority_mean_recall",
        "minority_mean_f1",
    ]

    for split_name in sorted(splits_seen):
        baseline_common_rec = None
        baseline_common_f1 = None

        # First compute baseline common performance for delta calculation
        if raw_records.get("baseline"):
            b_recs = [r[split_name]["common_mean_recall"] for r in raw_records["baseline"] if split_name in r and "common_mean_recall" in r[split_name]]
            b_f1s = [r[split_name]["common_mean_f1"] for r in raw_records["baseline"] if split_name in r and "common_mean_f1" in r[split_name]]
            if b_recs:
                baseline_common_rec = float(np.mean(b_recs))
            if b_f1s:
                baseline_common_f1 = float(np.mean(b_f1s))

        for cond in conditions:
            runs = [r[split_name] for r in raw_records[cond] if split_name in r]
            if not runs:
                continue

            row = {"split": split_name, "condition": cond, "n_seeds": len(runs)}
            for m in scalar_metrics:
                vals = [r[m] for r in runs if m in r]
                if vals:
                    mean, ci = mean_and_ci95(vals)
                    row[f"{m}_mean"] = round(mean, 4)
                    row[f"{m}_ci95"] = round(ci, 4)

            if baseline_common_rec is not None and "common_mean_recall_mean" in row:
                row["delta_common_recall_vs_baseline"] = round(row["common_mean_recall_mean"] - baseline_common_rec, 4)
            if baseline_common_f1 is not None and "common_mean_f1_mean" in row:
                row["delta_common_f1_vs_baseline"] = round(row["common_mean_f1_mean"] - baseline_common_f1, 4)

            summary_rows.append(row)

            # Per-class recall with 95% CI
            species_list = list(runs[0]["per_class_recall"].keys())
            for sp in species_list:
                sp_vals = [r["per_class_recall"][sp] for r in runs if sp in r["per_class_recall"]]
                mean, ci = mean_and_ci95(sp_vals)
                per_class_rows.append({
                    "split": split_name,
                    "condition": cond,
                    "species": sp,
                    "recall_mean": round(mean, 4),
                    "recall_ci95": round(ci, 4),
                })

    summary_df = pd.DataFrame(summary_rows)
    per_class_df = pd.DataFrame(per_class_rows)

    summary_df.to_csv(report_dir / "summary_metrics.csv", index=False)
    per_class_df.to_csv(report_dir / "per_class_recall.csv", index=False)

    print("\n=== Summary Results (Mean ± 95% CI) ===")
    print(summary_df.to_string(index=False))

    for split_name in sorted(splits_seen):
        plot_metric_bars(summary_df, split_name, report_dir / f"comparison_{split_name}.png")

    print(f"\nSaved CSV reports and plots to {report_dir}")


if __name__ == "__main__":
    main()
