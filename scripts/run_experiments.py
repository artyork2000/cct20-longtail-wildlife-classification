"""
Master runner: executes all 5 conditions across all configured random seeds,
holding dataset, splits, hyperparameters, and preprocessing strictly fixed.
"""

import argparse
from src.train import train_one_run
from src.utils import load_config


def main():
    parser = argparse.ArgumentParser(description="Run full multi-seed long-tail benchmark.")
    parser.add_argument("--config", type=str, default="configs/experiment_config.yaml")
    parser.add_argument("--conditions", nargs="+", default=None, help="Optional subset of conditions.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional subset of seeds.")
    args = parser.parse_args()

    config = load_config(args.config)
    conditions = args.conditions or config["conditions"]
    seeds = args.seeds or config["experiment"]["seeds"]

    total_runs = len(conditions) * len(seeds)
    run_idx = 0
    for cond in conditions:
        for seed in seeds:
            run_idx += 1
            print(f"\n================ RUN {run_idx}/{total_runs}: {cond} (seed={seed}) ================")
            train_one_run(config, condition=cond, seed=seed)


if __name__ == "__main__":
    main()
