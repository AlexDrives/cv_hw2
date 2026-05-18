"""Upload all experiment metrics.csv files to wandb for online curves."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import wandb

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

OUTPUTS_DIR = ROOT_DIR / "outputs"


def upload_experiment(exp_dir: Path) -> None:
    metrics_path = exp_dir / "metrics.csv"
    if not metrics_path.exists():
        print(f"  skip {exp_dir.name}: no metrics.csv")
        return

    df = pd.read_csv(metrics_path)
    wandb.init(
        project="cv_hw",
        name=exp_dir.name,
        reinit=True,
    )

    for _, row in df.iterrows():
        wandb.log({
            "train/loss": float(row["train_loss"]),
            "train/acc": float(row["train_acc"]),
            "val/loss": float(row["val_loss"]),
            "val/acc": float(row["val_acc"]),
            "epoch": int(row["epoch"]),
        })

    best_val = df["val_acc"].astype(float).max()
    wandb.run.summary["best_val_acc"] = best_val
    print(f"  uploaded {exp_dir.name}: {len(df)} epochs, best_val_acc={best_val:.4f}")
    wandb.finish()


def main():
    exp_dirs = sorted(p for p in OUTPUTS_DIR.iterdir() if p.is_dir())
    print(f"Uploading {len(exp_dirs)} experiments to wandb...")
    for exp_dir in exp_dirs:
        upload_experiment(exp_dir)
    print("Done.")


if __name__ == "__main__":
    main()
