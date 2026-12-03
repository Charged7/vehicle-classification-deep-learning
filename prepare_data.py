"""Автоматично завантажує готовий датасет CIFAR-100 і формує з нього
папку data/<клас>/*.png лише з класами транспортних засобів.

Запуск:
    python prepare_data.py              # 5 класів
    python prepare_data.py --extended   # 8 класів (+ трамвай, трактор, танк)
"""
import argparse
from pathlib import Path

from PIL import Image
from torchvision.datasets import CIFAR100

BASE = ["bicycle", "bus", "motorcycle", "pickup_truck", "train"]
EXTRA = ["streetcar", "tractor", "tank"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--extended", action="store_true")
    args = p.parse_args()

    wanted = BASE + (EXTRA if args.extended else [])
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    # Прибираємо порожні папки класів, що могли лишитися від попередніх спроб
    for d in out.iterdir():
        if d.is_dir() and not any(d.rglob("*")):
            d.rmdir()

    counts = {c: 0 for c in wanted}
    for is_train in (True, False):
        ds = CIFAR100(root="cifar_raw", train=is_train, download=True)
        idx_to_name = {ds.class_to_idx[c]: c for c in wanted}
        tag = "train" if is_train else "test"
        for i, (arr, label) in enumerate(zip(ds.data, ds.targets)):
            name = idx_to_name.get(label)
            if name is None:
                continue
            folder = out / name
            folder.mkdir(exist_ok=True)
            Image.fromarray(arr).save(folder / f"{tag}_{i}.png")
            counts[name] += 1

    print("Готово. Кількість зображень по класах:")
    for c, n in counts.items():
        print(f"  {c}: {n}")
    print(f"Разом: {sum(counts.values())}. Тепер можна запускати train.py --data {out}")


if __name__ == "__main__":
    main()