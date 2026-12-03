"""Демо: завантажуєш фото -> отримуєш тип транспортного засобу та карту Grad-CAM.

Запуск:
    python app.py --weights models/mobilenet.pt
"""
import argparse
import time
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from common import (IMG_SIZE, get_device, get_target_layer, get_transforms,
                    load_checkpoint)
from evaluate import grad_cam


def discover_checkpoints(default_weights: str) -> list[str]:
    found = [str(p).replace("\\", "/") for p in sorted(Path("models").glob("*.pt"))]
    default_norm = default_weights.replace("\\", "/")
    if Path(default_weights).exists() and default_norm not in found:
        found.insert(0, default_norm)
    return found or [default_norm]


def make_heatmap_overlay(rgb_img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    base = np.asarray(rgb_img.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
    heat = plt.cm.jet(cam)[..., :3]
    blended = np.clip((1.0 - alpha) * base + alpha * heat, 0.0, 1.0)
    return Image.fromarray(np.uint8(blended * 255))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/mobilenet.pt")
    p.add_argument("--share", action="store_true", help="публічне посилання Gradio")
    args = p.parse_args()

    device = get_device()
    checkpoints = discover_checkpoints(args.weights)
    default_ckpt = (args.weights.replace("\\", "/")
                    if Path(args.weights).exists() else checkpoints[0])
    tf = get_transforms(train=False)
    cache = {}

    def get_model(ckpt_path: str):
        if ckpt_path not in cache:
            cache[ckpt_path] = load_checkpoint(ckpt_path, device)
        return cache[ckpt_path]

    get_model(default_ckpt)

    def predict(img, ckpt_path: str):
        if img is None:
            return {}, None, "Будь ласка, завантажте зображення транспортного засобу."
        model, classes, name = get_model(ckpt_path)
        rgb = img.convert("RGB")
        t0 = time.perf_counter()
        x = tf(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        top_idx = int(np.argmax(probs))
        layer = get_target_layer(model, name)
        cam, _ = grad_cam(model, layer, x, top_idx)
        overlay = make_heatmap_overlay(rgb, cam)

        prob_dict = {c: float(prob) for c, prob in zip(classes, probs)}
        summary = (f"Модель: {name} | Клас: {classes[top_idx]} "
                   f"({probs[top_idx] * 100:.1f}%) | Час інференсу: {dt_ms:.1f} мс ({device})")
        return prob_dict, overlay, summary

    demo = gr.Interface(
        fn=predict,
        inputs=[
            gr.Image(type="pil", label="Фото транспортного засобу"),
            gr.Dropdown(choices=checkpoints, value=default_ckpt, label="Файл ваг моделі (.pt)"),
        ],
        outputs=[
            gr.Label(label="Ймовірності класів"),
            gr.Image(type="pil", label="Теплова карта уваги Grad-CAM"),
            gr.Textbox(label="Результат аналізу"),
        ],
        title="Класифікація транспортних засобів засобами глибокого навчання",
        description="Завантажте фотографію та оберіть збережену модель для класифікації й візуалізації Grad-CAM.",
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()