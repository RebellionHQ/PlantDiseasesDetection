import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from dataset import load_data
from model import get_model

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
WEIGHTS_PATH = ROOT_DIR / "model" / "weights" / "model.pth"


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data)
        total += labels.size(0)

        pbar.set_postfix({"loss": loss.item()})

    epoch_loss = running_loss / total
    epoch_acc = correct.double() / total
    return epoch_loss, epoch_acc.item()


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data)
            total += labels.size(0)

    val_loss = running_loss / total
    val_acc = correct.double() / total
    return val_loss, val_acc.item()


def save_checkpoint(model, class_names, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
        },
        path,
    )


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--weights", type=Path, default=WEIGHTS_PATH)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fine-tune-lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = _device()
    train_loader, val_loader, test_loader, class_names = load_data(
        data_dir=args.data,
        batch_size=args.batch_size,
        workers=args.workers,
    )

    print(f"Device: {device}")
    print(f"Classes: {len(class_names)}")
    print(
        f"Train: {len(train_loader.dataset)} | "
        f"Val: {len(val_loader.dataset)} | "
        f"Test: {len(test_loader.dataset)}"
    )

    model = get_model(classes=len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc = 0.0

    optimizer = optim.AdamW(model.classifier.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"Head ({epoch + 1}/{args.epochs}) | "
            f"TrainLoss: {train_loss:.4f} | TrainAcc: {train_acc:.4f} | "
            f"ValLoss: {val_loss:.4f} | ValAcc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(model, class_names, args.weights)
            print(f"Saved checkpoint: {args.weights}")

    for param in model.parameters():
        param.requires_grad = True

    # fine-tune
    # You, now I see, keeping everything inside
    # With youuuuuuuuuuuu
    # You, now I see, even when I close my eyes
    # WITH YOUUUUUUUUUUUUUUUUUUUU
    # ladies and gentlemen, Mr. Hahn!

    optimizer_ft = optim.AdamW(model.parameters(), lr=args.fine_tune_lr)
    scheduler_ft = optim.lr_scheduler.CosineAnnealingLR(
        optimizer_ft, T_max=max(1, args.fine_tune_epochs)
    )

    for epoch in range(args.fine_tune_epochs):
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer_ft, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler_ft.step()

        print(
            f"Fine-tune ({epoch + 1}/{args.fine_tune_epochs}) | "
            f"TrainLoss: {train_loss:.4f} | TrainAcc: {train_acc:.4f} | "
            f"ValLoss: {val_loss:.4f} | ValAcc: {val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(model, class_names, args.weights)
            print(f"Saved checkpoint: {args.weights}")

    if best_acc > 0 and args.weights.exists():
        checkpoint = torch.load(
            args.weights, map_location=device, weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Best val accuracy: {best_acc:.4f}")
    print(f"Test loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
