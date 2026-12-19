from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ml.data import load_pairs, slices_from_pairs
from app.ml.model import build_unet


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a 2D MONAI U-Net on validated paired NIfTI data.")
    parser.add_argument("--summary", type=Path, default=PROJECT_ROOT / "data" / "processed" / "dataset_summary.json")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "backend" / "models")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive.")
    if not args.summary.is_file():
        parser.error("Dataset summary is missing. Run backend/scripts/prepare_dataset.py first.")
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    if summary.get("status") != "scanned":
        parser.error("No downloaded imaging dataset was found. Follow the TCIA acquisition steps in README.md.")

    train_pairs = load_pairs(summary, args.dataset_root, "train")
    validation_pairs = load_pairs(summary, args.dataset_root, "validation")
    subjects = {
        pair["subject_key"]
        for pair in summary.get("paired_nifti", [])
        if pair.get("geometry_matches")
    }
    if len(subjects) < 3 or not train_pairs or not validation_pairs:
        parser.error("Training requires at least three paired subjects and non-empty patient-level train/validation splits.")

    import torch
    from monai.losses import DiceLoss
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x, train_y = slices_from_pairs(train_pairs)
    validation_x, validation_y = slices_from_pairs(validation_pairs)
    train_x = np.asarray([torch.nn.functional.interpolate(
        torch.from_numpy(item[None, None]), size=(256, 256), mode="bilinear", align_corners=False
    )[0, 0].numpy() for item in train_x], dtype=np.float32)
    train_y = np.asarray([torch.nn.functional.interpolate(
        torch.from_numpy(item[None, None].astype(np.float32)), size=(256, 256), mode="nearest"
    )[0, 0].numpy().astype(np.int64) for item in train_y], dtype=np.int64)
    validation_x = np.asarray([torch.nn.functional.interpolate(
        torch.from_numpy(item[None, None]), size=(256, 256), mode="bilinear", align_corners=False
    )[0, 0].numpy() for item in validation_x], dtype=np.float32)
    validation_y = np.asarray([torch.nn.functional.interpolate(
        torch.from_numpy(item[None, None].astype(np.float32)), size=(256, 256), mode="nearest"
    )[0, 0].numpy().astype(np.int64) for item in validation_y], dtype=np.int64)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x[:, None]), torch.from_numpy(train_y[:, None])),
        batch_size=args.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        TensorDataset(torch.from_numpy(validation_x[:, None]), torch.from_numpy(validation_y[:, None])),
        batch_size=args.batch_size,
        shuffle=False,
    )
    model = build_unet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    dice_loss = DiceLoss(to_onehot_y=True, softmax=True, include_background=False)
    cross_entropy = torch.nn.CrossEntropyLoss()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_model.pt"
    log_path = args.output_dir / "training_log.csv"
    best_dice = -1.0
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=["epoch", "train_loss", "validation_loss", "validation_dice", "validation_iou"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_losses = []
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = dice_loss(logits, masks) + cross_entropy(logits, masks[:, 0])
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            model.eval()
            validation_losses = []
            intersection = predicted_count = target_count = 0
            with torch.no_grad():
                for images, masks in validation_loader:
                    images, masks = images.to(device), masks.to(device)
                    logits = model(images)
                    validation_losses.append(float((dice_loss(logits, masks) + cross_entropy(logits, masks[:, 0])).cpu()))
                    predicted = logits.argmax(dim=1) == 1
                    target = masks[:, 0] == 1
                    intersection += int((predicted & target).sum().cpu())
                    predicted_count += int(predicted.sum().cpu())
                    target_count += int(target.sum().cpu())
            denominator = predicted_count + target_count
            validation_dice = (2 * intersection / denominator) if denominator else 1.0
            union = predicted_count + target_count - intersection
            validation_iou = intersection / union if union else 1.0
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(train_losses)),
                "validation_loss": float(np.mean(validation_losses)),
                "validation_dice": validation_dice,
                "validation_iou": validation_iou,
            }
            writer.writerow(row)
            log_file.flush()
            if validation_dice > best_dice:
                best_dice = validation_dice
                temporary_path = checkpoint_path.with_suffix(".tmp")
                torch.save({
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_dice": validation_dice,
                    "validation_iou": validation_iou,
                    "config": {
                        "architecture": "MONAI 2D U-Net",
                        "input_channels": 1,
                        "output_classes": 2,
                        "input_size": [256, 256],
                        "epochs_requested": args.epochs,
                        "learning_rate": args.learning_rate,
                        "dataset_summary": str(args.summary),
                    },
                }, temporary_path)
                temporary_path.replace(checkpoint_path)
            print(
                f"epoch={epoch}/{args.epochs} train_loss={row['train_loss']:.4f} "
                f"validation_dice={validation_dice:.4f} validation_iou={validation_iou:.4f}"
            )
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Training log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
