from __future__ import annotations

import csv
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score
from tqdm.auto import tqdm


def run_epoch(model, loader, criterion, optimizer, device, desc: str, scaler=None, use_amp: bool = False):
    training = optimizer is not None
    model.train(training)
    losses = []
    preds_all = []
    targets_all = []

    for inputs, targets in tqdm(loader, desc=desc, leave=False):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                enabled=use_amp,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            ):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        losses.append(loss.item() * inputs.size(0))
        preds_all.extend(outputs.argmax(dim=1).detach().cpu().tolist())
        targets_all.extend(targets.detach().cpu().tolist())

    average_loss = sum(losses) / len(loader.dataset)
    accuracy = accuracy_score(targets_all, preds_all)
    return average_loss, accuracy


def append_metrics(path: str | Path, row: dict) -> None:
    path = Path(path)
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)
