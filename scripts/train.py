from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import wandb
from torch import nn

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_experiment
from src.data import build_dataloaders
from src.engine import append_metrics, run_epoch
from src.models import BaselineCNN, ResNet18, ResNet34, ResNet50, SEResNet18, SEResNet34, SEResNet50, WideResNet, DenseNet121, DenseNet169
from src.plots import plot_training_curve
from src.utils import count_parameters, ensure_dir, get_device, now_ts, save_json, save_yaml, seed_everything

NUM_CLASSES = 100


def build_model(config: dict) -> torch.nn.Module:
    name = config["model"]["name"]
    if name == "baseline":
        return BaselineCNN(
            num_classes=NUM_CLASSES,
            use_bn=config["model"].get("use_bn", True),
            width=config["model"].get("width", 1.0),
        )
    if name == "resnet18":
        return ResNet18(num_classes=NUM_CLASSES)
    if name == "resnet34":
        return ResNet34(num_classes=NUM_CLASSES)
    if name == "resnet50":
        return ResNet50(num_classes=NUM_CLASSES)
    if name == "seresnet18":
        return SEResNet18(num_classes=NUM_CLASSES)
    if name == "seresnet34":
        return SEResNet34(num_classes=NUM_CLASSES)
    if name == "seresnet50":
        return SEResNet50(num_classes=NUM_CLASSES)
    if name == "wrn":
        return WideResNet(
            num_classes=NUM_CLASSES,
            depth=config["model"].get("depth", 28),
            widen_factor=config["model"].get("widen_factor", 10),
            dropout=config["model"].get("dropout", 0.3),
        )
    if name == "densenet121":
        return DenseNet121(num_classes=NUM_CLASSES)
    if name == "densenet169":
        return DenseNet169(num_classes=NUM_CLASSES)
    raise ValueError(f"Unsupported model: {name}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train CIFAR-100 classification experiments.")
    parser.add_argument("--exp", required=True, help="Experiment name defined in configs/experiments.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for training epochs")
    parser.add_argument("--wandb", action="store_true", default=False, help="Log to Weights & Biases")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_experiment(args.exp)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    seed_everything(config["seed"])
    device = get_device()
    out_dir = ensure_dir(ROOT_DIR / "outputs" / args.exp)
    save_yaml(out_dir / "used_config.yaml", config)

    use_cutout = bool(config["data"].get("use_cutout", False))

    wandb_enabled = args.wandb
    if wandb_enabled:
        wandb.init(
            project="cv_hw",
            name=config["exp_name"],
            config={
                "model": config["model"]["name"],
                "epochs": config["training"]["epochs"],
                "batch_size": config["training"]["batch_size"],
                "lr": config["training"]["lr"],
                "weight_decay": config["training"]["weight_decay"],
                "use_augmentation": config["data"]["use_augmentation"],
                "use_cutout": use_cutout,
            },
            reinit=True,
        )

    data_bundle = build_dataloaders(
        data_dir=ROOT_DIR / "data",
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"],
        seed=config["seed"],
        use_augmentation=config["data"]["use_augmentation"],
        use_cutout=use_cutout,
    )
    model = build_model(config).to(device)
    criterion = nn.CrossEntropyLoss()
    opt_name = config["training"].get("optimizer", "adamw")
    if opt_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["training"]["lr"],
            momentum=config["training"].get("momentum", 0.9),
            weight_decay=config["training"]["weight_decay"],
            nesterov=config["training"].get("nesterov", True),
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["training"]["lr"],
            weight_decay=config["training"]["weight_decay"],
        )
    use_amp = bool(config["training"].get("use_amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["training"]["epochs"],
    )

    metrics_path = out_dir / "metrics.csv"
    if metrics_path.exists():
        metrics_path.unlink()

    best_val_acc = -1.0
    best_epoch = -1
    training_start = now_ts()

    for epoch in range(1, config["training"]["epochs"] + 1):
        epoch_start = now_ts()
        train_loss, train_acc = run_epoch(
            model, data_bundle.train_loader, criterion, optimizer, device,
            desc=f"Epoch {epoch:3d}/{config['training']['epochs']} train",
            scaler=scaler, use_amp=use_amp,
        )
        val_loss, val_acc = run_epoch(
            model, data_bundle.val_loader, criterion, None, device,
            desc=f"Epoch {epoch:3d}/{config['training']['epochs']} val  ",
            use_amp=use_amp,
        )
        scheduler.step()

        append_metrics(
            metrics_path,
            {
                "epoch": epoch,
                "train_loss": f"{train_loss:.6f}",
                "train_acc": f"{train_acc:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "val_acc": f"{val_acc:.6f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            },
        )

        if wandb_enabled:
            wandb.log({
                "train/loss": train_loss,
                "train/acc": train_acc,
                "val/loss": val_loss,
                "val/acc": val_acc,
                "lr": scheduler.get_last_lr()[0],
                "epoch": epoch,
            })

        save_dict = {
            "epoch": epoch,
            "config": config,
            "model_state_dict": model.state_dict(),
        }
        torch.save(save_dict, out_dir / "last.pt")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(save_dict, out_dir / "best.pt")

        epoch_secs = now_ts() - epoch_start
        print(f"Epoch {epoch:3d} | train loss {train_loss:.4f} acc {train_acc:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f} | {epoch_secs:.1f}s")

    total_secs = now_ts() - training_start
    n_params = count_parameters(model)
    summary = {
        "exp_name": config["exp_name"],
        "best_val_acc": round(best_val_acc, 6),
        "best_epoch": best_epoch,
        "parameter_count": n_params,
        "training_time_seconds": round(total_secs, 1),
    }
    save_json(out_dir / "result_summary.json", summary)
    plot_training_curve(metrics_path, out_dir / "train_curve.png", title=config["exp_name"])
    if wandb_enabled:
        wandb.run.summary["best_val_acc"] = best_val_acc
        wandb.run.summary["best_epoch"] = best_epoch
        wandb.run.summary["parameter_count"] = n_params
        wandb.finish()
    print(f"Done. best_val_acc={best_val_acc:.4f} epoch={best_epoch} params={n_params:,}")


if __name__ == "__main__":
    main()
