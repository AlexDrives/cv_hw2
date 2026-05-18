from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.plots import plot_model_comparison, plot_training_curve
from src.utils import ensure_dir

OUTPUTS_DIR = ROOT_DIR / "outputs"


def main():
    summary_records = []
    for exp_dir in sorted(p for p in OUTPUTS_DIR.iterdir() if p.is_dir()):
        summary_path = exp_dir / "result_summary.json"
        metrics_path = exp_dir / "metrics.csv"
        if not summary_path.exists():
            continue
        with summary_path.open("r", encoding="utf-8") as f:
            summary_records.append(json.load(f))
        if metrics_path.exists() and not (exp_dir / "train_curve.png").exists():
            plot_training_curve(metrics_path, exp_dir / "train_curve.png", title=exp_dir.name)

    if not summary_records:
        raise RuntimeError("No experiment summaries found under outputs/.")

    summary_df = pd.DataFrame(summary_records).sort_values(by="exp_name")
    ensure_dir(OUTPUTS_DIR / "figures")
    ensure_dir(OUTPUTS_DIR / "summaries")
    summary_df.to_csv(
        OUTPUTS_DIR / "summaries" / "experiment_summary.csv", index=False, encoding="utf-8-sig"
    )

    available = summary_df.dropna(subset=["test_acc"]).copy()
    if not available.empty:
        plot_model_comparison(available, OUTPUTS_DIR / "figures" / "model_comparison.png")

    main_exp_name = "e5_resnet_se"
    main_metrics = OUTPUTS_DIR / main_exp_name / "metrics.csv"
    if main_metrics.exists():
        plot_training_curve(
            main_metrics, OUTPUTS_DIR / "figures" / "main_model_curve.png", title=main_exp_name
        )

    print(summary_df[["exp_name", "best_val_acc", "test_acc"]])


if __name__ == "__main__":
    main()
