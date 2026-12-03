"""Навчання моделі.

Приклади:
    python train.py --data data --model cnn --epochs 25
    python train.py --data data --model resnet18 --epochs 10
    python train.py --data data --model mobilenet --epochs 10
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from common import MODEL_NAMES, build_model, get_device, get_loaders, save_checkpoint


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += x.size(0)
    return total_loss / total, correct / total


def plot_history(h, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(h["train_loss"], label="train")
    ax[0].plot(h["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[1].plot(h["train_acc"], label="train")
    ax[1].plot(h["val_acc"], label="val")
    ax[1].set_title("Accuracy")
    for a in ax:
        a.set_xlabel("Епоха")
        a.legend()
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--model", choices=MODEL_NAMES, default="mobilenet")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=None)
    args = p.parse_args()

    lr = args.lr or (1e-3 if args.model == "cnn" else 3e-4)
    device = get_device()
    print(f"Пристрій: {device}")

    train_dl, val_dl, _, classes = get_loaders(args.data, args.batch)
    print(f"Класи ({len(classes)}): {classes}")

    model = build_model(args.model, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, t0 = 0.0, time.time()

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, criterion, device)
        scheduler.step()
        for k, v in zip(hist, (tr_loss, tr_acc, va_loss, va_acc)):
            hist[k].append(v)
        mark = ""
        if va_acc > best_acc:
            best_acc = va_acc
            save_checkpoint(f"models/{args.model}.pt", args.model, model, classes)
            mark = "  <- збережено"
        print(f"Епоха {epoch:02d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.3f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.3f}{mark}")

    hist["train_time_sec"] = round(time.time() - t0, 1)
    hist["best_val_acc"] = best_acc
    with open(f"results/{args.model}_history.json", "w") as f:
        json.dump(hist, f, indent=2)
    plot_history(hist, f"results/{args.model}_curves.png", f"Навчання: {args.model}")
    print(f"Готово. Найкраща val accuracy: {best_acc:.3f}, час: {hist['train_time_sec']} с")


if __name__ == "__main__":
    main()
