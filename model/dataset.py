import csv
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

SPLITS = {"train": "Training", "val": "Validation", "test": "Test"}
MIN_TRAIN_IMAGES = 60

train_transform = transforms.Compose(
    [
        transforms.RandomRotation(25, fill=(128, 128, 128)),
        transforms.RandomResizedCrop(224, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(
            brightness=0.25, contrast=0.2, saturation=0.2, hue=0.03
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)

test_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


def _read_metadata(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def _class_key(row: dict) -> tuple[str, str]:
    return (row["Plant"], row["Disease"])


def _filter_rows(rows: list[dict]) -> list[dict]:
    counts = Counter(
        _class_key(row) for row in rows if row["Split"] == SPLITS["train"]
    )
    return [row for row in rows if counts[_class_key(row)] >= MIN_TRAIN_IMAGES]


def _slug(text: str) -> str:
    return "_".join(text.split())


def _label(plant: str, disease: str) -> str:
    return f"{_slug(plant)}___{_slug(disease)}"


def _class_names(rows: list[dict]) -> list[str]:
    names = {}
    for row in rows:
        names[int(row["Index"])] = _label(row["Plant"], row["Disease"])
    return [names[index] for index in sorted(names)]


def _label_map(rows: list[dict]) -> dict[int, int]:
    indices = sorted({int(row["Index"]) for row in rows})
    return {old: new for new, old in enumerate(indices)}


class PlantDataset(Dataset):
    def __init__(
        self,
        root: Path,
        split: str,
        transform,
        rows: list[dict],
        classes: list[str],
        label_map: dict[int, int],
    ):
        self.root = Path(root)
        self.transform = transform
        self.class_names = classes
        self.samples = [
            (
                self.root / "images" / split / row["Name"],
                label_map[int(row["Index"])],
            )
            for row in rows
            if row["Split"] == SPLITS[split]
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_data(data_dir=DATA_DIR, batch_size: int = 32, workers: int = 2):
    root = Path(data_dir)
    rows = _filter_rows(_read_metadata(root / "Metadata.csv"))
    classes = _class_names(rows)
    label_map = _label_map(rows)

    train_dataset = PlantDataset(
        root, "train", train_transform, rows, classes, label_map
    )
    val_dataset = PlantDataset(
        root, "val", test_transform, rows, classes, label_map
    )
    test_dataset = PlantDataset(
        root, "test", test_transform, rows, classes, label_map
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, classes