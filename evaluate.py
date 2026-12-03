"""Оцінка моделі на тестовій вибірці: метрики, матриця помилок, Grad-CAM.

Приклад:
    python evaluate.py --data data --weights models/resnet18.pt
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

from common import (IMG_SIZE, MEAN, STD, get_datasets, get_device,
                    get_target_layer, load_checkpoint)


def predict_all(model, loader, device):
    ys, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            ys += y.tolist()
    return np.array(ys), np.array(preds)


def measure_speed(model, device, runs=50):
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    with torch.no_grad():
        for _ in range(10):  # прогрів
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.time() - t) / runs * 1000  # мс на зображення


def plot_confusion(cm, classes, path, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    thr = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black")
    ax.set_xlabel("Передбачено")
    ax.set_ylabel("Справжній клас")
    ax.set_title(title)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grad_cam(model, layer, x, class_idx=None):
    """Повертає (теплову карту 0..1 розміром IMG_SIZE x IMG_SIZE, індекс класу)."""
    store = {}

    def fwd_hook(module, inp, out):
        store["act"] = out.detach()
        out.register_hook(lambda g: store.__setitem__("grad", g.detach()))

    handle = layer.register_forward_hook(fwd_hook)
    model.zero_grad()
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        logits = model(x)
        idx = int(logits.argmax(1)) if class_idx is None else class_idx
        logits[0, idx].backward()
    handle.remove()

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    cam = cam[0, 0].cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, idx


def denorm(t):
    img = t.cpu().numpy().transpose(1, 2, 0) * np.array(STD) + np.array(MEAN)
    return np.clip(img, 0, 1)


def plot_gradcam(model, name, test_ds, classes, device, path, n=6):
    layer = get_target_layer(model, name)
    step = max(1, len(test_ds) // n)
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.6))
    for k in range(n):
        x, y = test_ds[(k * step) % len(test_ds)]
        cam, pred = grad_cam(model, layer, x.unsqueeze(0).to(device))
        img = denorm(x)
        heat = plt.cm.jet(cam)[..., :3]
        axes[0, k].imshow(img)
        axes[0, k].set_title(f"Справжній: {classes[y]}", fontsize=8)
        axes[1, k].imshow(0.6 * img + 0.4 * heat)
        axes[1, k].set_title(f"Передбачено: {classes[pred]}", fontsize=8,
                             color="green" if pred == y else "red")
        axes[0, k].axis("off")
        axes[1, k].axis("off")
    fig.suptitle(f"Grad-CAM: {name}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--weights", required=True)
    args = p.parse_args()

    device = get_device()
    model, classes, name = load_checkpoint(args.weights, device)
    _, _, test_ds, _ = get_datasets(args.data)
    test_dl = torch.utils.data.DataLoader(test_ds, batch_size=32, num_workers=2)

    y_true, y_pred = predict_all(model, test_dl, device)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    params = sum(p.numel() for p in model.parameters())
    size_mb = Path(args.weights).stat().st_size / 1e6
    ms = measure_speed(model, device)

    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))
    print(f"Модель: {name} | Accuracy {acc:.4f} | Macro P {prec:.4f} R {rec:.4f} F1 {f1:.4f}")
    print(f"Параметрів: {params:,} | Файл: {size_mb:.1f} МБ | Інференс: {ms:.1f} мс/зобр. ({device})")

    Path("results").mkdir(exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, classes, f"results/{name}_confusion.png", f"Матриця помилок: {name}")
    plot_gradcam(model, name, test_ds, classes, device, f"results/{name}_gradcam.png")

    with open(f"results/{name}_metrics.json", "w") as f:
        json.dump({"model": name, "accuracy": acc, "precision_macro": prec,
                   "recall_macro": rec, "f1_macro": f1, "params": params,
                   "size_mb": round(size_mb, 2), "inference_ms": round(ms, 2),
                   "device": str(device)}, f, indent=2)
    print("Графіки та метрики збережено в results/")


if __name__ == "__main__":
    main()
