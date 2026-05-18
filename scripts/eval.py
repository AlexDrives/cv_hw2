from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import build_dataloaders
from src.models import BaselineCNN, ResNet18, ResNet34, ResNet50, SEResNet18, SEResNet34, SEResNet50, WideResNet, DenseNet121, DenseNet169
from src.plots import plot_confusion_matrix
from src.utils import get_device, save_json, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint on CIFAR-100 test split.")
    parser.add_argument("--exp", help="Experiment name under outputs/")
    parser.add_argument("--ckpt", help="Optional checkpoint path. Defaults to outputs/<exp>/best.pt")
    return parser.parse_args()


def build_model(config: dict):
    name = config["model"]["name"]
    if name == "baseline":
        return BaselineCNN(
            num_classes=100,
            use_bn=config["model"].get("use_bn", True),
            width=config["model"].get("width", 1.0),
        )
    if name == "resnet18":
        return ResNet18(num_classes=100)
    if name == "resnet34":
        return ResNet34(num_classes=100)
    if name == "resnet50":
        return ResNet50(num_classes=100)
    if name == "seresnet18":
        return SEResNet18(num_classes=100)
    if name == "seresnet34":
        return SEResNet34(num_classes=100)
    if name == "seresnet50":
        return SEResNet50(num_classes=100)
    if name == "wrn":
        return WideResNet(
            num_classes=100,
            depth=config["model"].get("depth", 28),
            widen_factor=config["model"].get("widen_factor", 10),
            dropout=config["model"].get("dropout", 0.3),
        )
    if name == "densenet121":
        return DenseNet121(num_classes=100)
    if name == "densenet169":
        return DenseNet169(num_classes=100)
    raise ValueError(f"Unsupported model: {name}")


def main():
    args = parse_args()
    if args.exp is None and args.ckpt is None:
        raise ValueError("Provide --exp or --ckpt.")

    ckpt_path = Path(args.ckpt) if args.ckpt else ROOT_DIR / "outputs" / args.exp / "best.pt"
    exp_dir = ckpt_path.parent
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    seed_everything(config["seed"])

    device = get_device()
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    data_bundle = build_dataloaders(
        data_dir=ROOT_DIR / "data",
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
        seed=config["seed"],
        use_augmentation=config["data"]["use_augmentation"],
    )

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in data_bundle.test_loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(targets.numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    cm = confusion_matrix(y_true, y_pred)
    test_acc = float(accuracy_score(y_true, y_pred))

    top5_preds = []
    with torch.no_grad():
        for inputs, _ in data_bundle.test_loader:
            inputs = inputs.to(device, non_blocking=True)
            outputs = model(inputs)
            _, top5 = outputs.topk(5, dim=1)
            top5_preds.append(top5.cpu().numpy())

    top5_preds = np.concatenate(top5_preds)
    top5_acc = float(np.mean([y_true[i] in top5_preds[i] for i in range(len(y_true))]))

    per_class_correct = cm.diagonal()
    per_class_total = cm.sum(axis=1)
    per_class_accuracy = {
        data_bundle.class_names[i]: float(per_class_correct[i] / per_class_total[i])
        if per_class_total[i] > 0 else 0.0
        for i in range(100)
    }

    worst_5 = sorted(per_class_accuracy.items(), key=lambda kv: kv[1])[:5]
    best_5 = sorted(per_class_accuracy.items(), key=lambda kv: kv[1], reverse=True)[:5]

    print(f"\n{'='*60}")
    print(f"  {exp_dir.name}  Evaluation Results")
    print(f"{'='*60}")
    print(f"  Test Accuracy (Top-1): {test_acc:.4f}")
    print(f"  Test Accuracy (Top-5): {top5_acc:.4f}")
    print(f"  Checkpoint Epoch     : {checkpoint['epoch']}")
    print(f"\n  Best 5 Classes:")
    for cls_name, acc in best_5:
        print(f"    {cls_name:20s}  {acc:.4f}")
    print(f"\n  Worst 5 Classes:")
    for cls_name, acc in worst_5:
        print(f"    {cls_name:20s}  {acc:.4f}")
    print(f"{'='*60}\n")

    summary_path = exp_dir / "result_summary.json"
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    summary.update(
        {
            "test_acc": test_acc,
            "top5_acc": top5_acc,
            "per_class_accuracy": per_class_accuracy,
            "checkpoint_epoch": checkpoint["epoch"],
        }
    )
    save_json(summary_path, summary)


if __name__ == "__main__":
    main()
