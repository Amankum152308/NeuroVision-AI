from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.dataset import save_dataset_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory MRI files and candidate segmentation masks.")
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "processed" / "dataset_summary.json")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic patient-group split seed.")
    args = parser.parse_args()
    try:
        summary = save_dataset_summary(args.input, args.output, args.seed)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": summary["status"], "summary": summary["summary"], "output": str(args.output)}, indent=2))
    if summary["status"] == "dataset_not_downloaded":
        print("\n".join(f"- {step}" for step in summary["next_steps"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
