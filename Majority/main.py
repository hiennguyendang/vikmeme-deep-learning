from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baseline_common.data import default_data_dir, resolve_split, MemeDataset, ID_TO_LABEL
from baseline_common.metrics import classification_metrics


def run(data_dir: Path, output_dir: Path) -> dict:
    train = MemeDataset(resolve_split(data_dir, "train"))
    test = MemeDataset(resolve_split(data_dir, "test"))
    majority_id = int(sum(train.labels) * 2 > len(train.labels))
    # A constant score keeps ranking metrics well-defined as the majority baseline.
    scores = [float(majority_id)] * len(test)
    metrics = classification_metrics(test.labels, scores)
    metrics["model"] = "majority"
    metrics["majority_label"] = ID_TO_LABEL[majority_id]
    metrics["train_support"] = {
        "harmless": train.labels.count(0),
        "harmful": train.labels.count(1),
    }
    predictions = [
        {
            "sample_id": sample["sample_id"],
            "label": ID_TO_LABEL[sample["label"]],
            "prediction": ID_TO_LABEL[majority_id],
            "harmful_probability": float(majority_id),
        }
        for sample in test.samples
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (output_dir / "predictions_test.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a majority-label reference baseline.")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    print(json.dumps(run(args.data_dir, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
