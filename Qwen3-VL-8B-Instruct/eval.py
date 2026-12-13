import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baseline_common.metrics import classification_metrics
from configs import cfg


def compute_metrics(outputs, threshold=0.5):
    y_true, y_scores = [], []
    missing = []
    for item in outputs:
        label = str(item.get("label", "")).strip().lower()
        prediction = item.get("prediction")
        pred_label = prediction.get("label") if isinstance(prediction, dict) else None
        if label not in {"harmless", "harmful"} or pred_label not in {"harmless", "harmful"}:
            missing.append(item.get("image") or item.get("name") or "<unknown>")
            continue
        y_true.append(int(label == "harmful"))
        score = prediction.get("harmful_probability")
        if isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0:
            y_scores.append(float(score))
        else:
            y_scores.append(float(pred_label == "harmful"))
    if missing:
        raise ValueError(
            f"Missing/invalid truth or prediction label for {len(missing)} samples; "
            f"first: {missing[:5]}"
        )
    metrics = classification_metrics(y_true, y_scores, threshold=threshold)
    if not all(
        isinstance(item.get("prediction"), dict)
        and isinstance(item["prediction"].get("harmful_probability"), (int, float))
        for item in outputs
    ):
        metrics["harmful_roc_auc"] = None
        metrics["harmful_pr_auc"] = None
        metrics["ranking_metric_note"] = "Qwen output has hard labels only; no calibrated scores were supplied."
    return metrics


def main(prediction_path=None, performance_path=None):
    prediction_path = Path(prediction_path or cfg.output_path)
    performance_path = Path(performance_path or cfg.performance_path)
    outputs = json.loads(prediction_path.read_text(encoding="utf-8"))
    if not isinstance(outputs, list) or not outputs:
        raise ValueError(f"Prediction file must be a non-empty JSON array: {prediction_path}")
    metrics = compute_metrics(outputs)
    metadata_path = prediction_path.with_name(f"{prediction_path.stem}_metadata.json")
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
    )
    metrics["model"] = metadata.get("model_name", cfg.model_name)
    metrics["shots_per_class"] = int(metadata.get("shots_per_class", cfg.shots_per_class))
    metrics["prediction_count"] = len(outputs)
    if metadata:
        metrics["inference_metadata"] = metadata
    performance_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = performance_path.with_suffix(performance_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(performance_path)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved Qwen3-VL predictions.")
    parser.add_argument("--predictions", type=Path, default=cfg.output_path)
    parser.add_argument("--output", type=Path, default=cfg.performance_path)
    args = parser.parse_args()
    print(json.dumps(main(args.predictions, args.output), ensure_ascii=False, indent=2))
