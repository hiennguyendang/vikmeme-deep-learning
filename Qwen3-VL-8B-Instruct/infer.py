import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from configs import cfg
from helpers import safely_process_sample
from model import load_model_and_processor
from prompts import format_modality_prompt, system_prompt


def select_few_shot_examples(train_path, image_dir, shots_per_class, seed):
    if shots_per_class <= 0:
        return []
    records = json.loads(Path(train_path).read_text(encoding="utf-8"))
    rng = random.Random(seed)
    selected = []
    for label in ("harmless", "harmful"):
        candidates = [
            item for item in records
            if str(item.get("label", "")).strip().lower() == label
            and item.get("image")
            and (Path(image_dir) / str(item["image"])).is_file()
        ]
        if len(candidates) < shots_per_class:
            raise ValueError(
                f"Requested {shots_per_class} {label} few-shot examples but only "
                f"{len(candidates)} valid train examples are available"
            )
        selected.extend(rng.sample(candidates, shots_per_class))
    rng.shuffle(selected)
    return selected


def _read_existing(path):
    if not path.is_file():
        return {}
    outputs = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(outputs, list):
        raise ValueError(f"Existing prediction file must contain a JSON array: {path}")
    valid = {}
    for item in outputs:
        image_name = item.get("image") or item.get("name")
        prediction = item.get("prediction")
        if image_name and isinstance(prediction, dict) and prediction.get("label") in {"harmful", "harmless"}:
            valid[str(image_name)] = item
    return valid


def _atomic_save(path, outputs):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _atomic_save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def build_parser():
    parser = argparse.ArgumentParser(description="Run Qwen3-VL inference on ViHarMe.")
    parser.add_argument("--data-dir", type=Path, default=cfg.data_dir)
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--test-file", type=Path, default=None)
    parser.add_argument("--train-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=cfg.output_path)
    parser.add_argument("--model-name", default=cfg.model_name)
    parser.add_argument("--revision", default=cfg.model_revision)
    parser.add_argument("--shots-per-class", type=int, default=cfg.shots_per_class)
    parser.add_argument(
        "--modality", choices=("multimodal", "image_only", "text_only"),
        default="multimodal", help="Restrict evidence to image or OCR for modality ablations.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=cfg.max_new_tokens)
    parser.add_argument("--max-retries", type=int, default=cfg.max_retries)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=cfg.seed)
    parser.add_argument("--local-files-only", action="store_true", default=cfg.local_files_only)
    parser.add_argument("--no-resume", action="store_false", dest="resume", default=True)
    return parser


def main(args=None):
    args = args or build_parser().parse_args()
    if args.shots_per_class < 0 or args.max_new_tokens < 1 or args.max_retries < 1:
        raise ValueError("shots-per-class must be non-negative; token and retry limits must be positive")
    image_dir = args.image_dir or (args.data_dir / "images")
    test_file = args.test_file or (args.data_dir / "test.json")
    train_file = args.train_file or (args.data_dir / "train.json")
    test_json = json.loads(Path(test_file).read_text(encoding="utf-8"))
    if not isinstance(test_json, list):
        raise ValueError("Test annotations must be a JSON array")
    if args.max_samples is not None:
        test_json = test_json[:args.max_samples]
    if not test_json:
        raise ValueError("No test samples selected")
    few_shot_examples = select_few_shot_examples(
        train_file, image_dir, args.shots_per_class, args.seed
    )
    predictions_by_id = _read_existing(args.output) if args.resume else {}
    metadata_path = args.output.with_name(f"{args.output.stem}_metadata.json")
    modality_instruction = {
        "multimodal": "",
        "image_only": "\n\nFor this experiment, use visible image evidence only; ignore OCR.",
        "text_only": "\n\nFor this experiment, use OCR text only; do not infer visual evidence.",
    }[args.modality]
    prompt_hash = hashlib.sha256(
        (system_prompt + modality_instruction + format_modality_prompt("", args.modality)).encode("utf-8")
    ).hexdigest()
    metadata = {
        "model_name": args.model_name,
        "revision": args.revision,
        "test_file": str(test_file),
        "train_file": str(train_file) if args.shots_per_class else None,
        "shots_per_class": int(args.shots_per_class),
        "modality": args.modality,
        "few_shot_train_images": [str(item.get("image") or item.get("name")) for item in few_shot_examples],
        "seed": int(args.seed),
        "max_new_tokens": int(args.max_new_tokens),
        "max_retries": int(args.max_retries),
        "prompt_sha256": prompt_hash,
        "requested_test_samples": len(test_json),
        "completed_test_samples": len(predictions_by_id),
    }
    if args.resume and args.output.is_file():
        if not metadata_path.is_file():
            raise ValueError(
                f"Cannot safely resume {args.output}: run metadata is missing. "
                "Use --no-resume or choose a new --output path."
            )
        previous = json.loads(metadata_path.read_text(encoding="utf-8"))
        keys = ("model_name", "revision", "shots_per_class", "modality", "seed", "max_new_tokens", "prompt_sha256")
        changed = [key for key in keys if previous.get(key) != metadata.get(key)]
        if changed:
            raise ValueError(
                "Cannot resume predictions generated with different settings: "
                + ", ".join(changed)
                + ". Use --no-resume or choose a new --output path."
            )
    _atomic_save_json(metadata_path, metadata)
    model, processor = load_model_and_processor(
        args.model_name,
        revision=args.revision,
        local_files_only=args.local_files_only,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
    )
    if torch.cuda.is_available() and hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    for index, sample in enumerate(test_json, start=1):
        sample_id = str(sample.get("image") or sample.get("name") or index)
        if sample_id in predictions_by_id:
            print(f"skip existing {index}/{len(test_json)}: {sample_id}")
            continue
        print(f"infer {index}/{len(test_json)}: {sample_id}")
        prediction = safely_process_sample(
            sample,
            model,
            processor,
            image_dir,
            examples=few_shot_examples,
            max_new_tokens=args.max_new_tokens,
            max_retries=args.max_retries,
            modality=args.modality,
        )
        predictions_by_id[sample_id] = prediction
        ordered = [
            predictions_by_id[str(item.get("image") or item.get("name") or position)]
            for position, item in enumerate(test_json, start=1)
            if str(item.get("image") or item.get("name") or position) in predictions_by_id
        ]
        _atomic_save(args.output, ordered)
        metadata["completed_test_samples"] = len(ordered)
        _atomic_save_json(metadata_path, metadata)
    final_ordered = [
        predictions_by_id[str(item.get("image") or item.get("name") or position)]
        for position, item in enumerate(test_json, start=1)
        if str(item.get("image") or item.get("name") or position) in predictions_by_id
    ]
    _atomic_save(args.output, final_ordered)
    metadata["completed_test_samples"] = len(final_ordered)
    _atomic_save_json(metadata_path, metadata)
    return args.output


if __name__ == "__main__":
    result = main()
    print(f"Predictions saved to {result}")
