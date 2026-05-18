from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid")


def plot_training_curve(metrics_path: str | Path, save_path: str | Path, title: str) -> None:
    df = pd.read_csv(metrics_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title(f"{title} Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["train_acc"], label="Train Acc", linewidth=2)
    axes[1].plot(df["epoch"], df["val_acc"], label="Val Acc", linewidth=2)
    axes[1].set_title(f"{title} Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm, labels, save_path: str | Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)
    fig.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(summary_df: pd.DataFrame, save_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=summary_df,
        x="exp_name",
        y="test_acc",
        hue="exp_name",
        palette="crest",
        legend=False,
        ax=ax,
    )
    ax.set_title("Test Accuracy Comparison Across Experiments")
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Test Accuracy")
    ax.set_ylim(0, 1.0)
    for idx, row in summary_df.reset_index(drop=True).iterrows():
        ax.text(idx, row["test_acc"] + 0.01, f"{row['test_acc']:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
