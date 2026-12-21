from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.ml.training import PATCH_SIZE, train_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the NeuroVision 3D U-Net on patient-split NIfTI pairs.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "training_dataset",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "backend" / "models")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patch-size", type=int, nargs=3, default=PATCH_SIZE, metavar=("X", "Y", "Z"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive.")
    try:
        result = train_model(
            args.dataset_root,
            args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            patch_size=tuple(args.patch_size),
            device_preference=args.device,
            progress=lambda update: print(json.dumps(update), flush=True),
        )
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
