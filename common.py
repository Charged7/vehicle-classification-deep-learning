"""Спільні функції: дані, моделі, збереження/завантаження ваг."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SEED = 42
MODEL_NAMES = ["cnn", "resnet18", "mobilenet"]


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_datasets(data_dir):
    """Папка data_dir/<клас>/*.jpg -> train/val/test у співвідношенні 70/15/15."""
    full_train = datasets.ImageFolder(data_dir, transform=get_transforms(True))
    full_eval = datasets.ImageFolder(data_dir, transform=get_transforms(False))
    n = len(full_train)
    g = torch.Generator().manual_seed(SEED)  # однаковий поділ у train та evaluate
    perm = torch.randperm(n, generator=g).tolist()
    n_train, n_val = int(0.7 * n), int(0.15 * n)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    return (Subset(full_train, train_idx), Subset(full_eval, val_idx),
            Subset(full_eval, test_idx), full_train.classes)


def get_loaders(data_dir, batch_size=32, num_workers=2):
    train_ds, val_ds, test_ds, classes = get_datasets(data_dir)
    train_dl = DataLoader(train_ds, batch_size, shuffle=True, num_workers=num_workers)
    val_dl = DataLoader(val_ds, batch_size, num_workers=num_workers)
    test_dl = DataLoader(test_ds, batch_size, num_workers=num_workers)
    return train_dl, val_dl, test_dl, classes


class SimpleCNN(nn.Module):
    """Baseline: проста згорткова мережа з 4 блоків."""

    def __init__(self, num_classes):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name, num_classes, pretrained=True):
    if name == "cnn":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        w = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if name == "mobilenet":
        w = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    raise ValueError(f"Невідома модель: {name}")


def get_target_layer(model, name):
    """Шар, на якому будується Grad-CAM."""
    if name == "cnn":
        return model.features[-1]
    if name == "resnet18":
        return model.layer4[-1]
    return model.features[-1]


def save_checkpoint(path, name, model, classes):
    torch.save({"model": name, "state_dict": model.state_dict(),
                "classes": classes}, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["model"], len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["classes"], ckpt["model"]
