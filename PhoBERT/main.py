from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baseline_common.data import (
    MemeDataset,
    PhoBERTWordSegmenter,
    TextCollator,
    class_weights_from_labels,
    make_loader,
    resolve_split,
)
from baseline_common.finetuning import (
    configure_partial_finetuning,
    enable_gradient_checkpointing,
    partial_finetuning_parameter_groups,
)
from baseline_common.training import fit_model, resolve_device, seed_everything
try:
    from .config import TrainConfig
except ImportError:
    from config import TrainConfig


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train the PhoBERT Vietnamese text baseline.")
    parser.add_argument("--data-dir", type=Path, default=defaults.data_dir)
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument("--pretrained-name", default=defaults.pretrained_name)
    parser.add_argument(
        "--trainable-layers",
        type=int,
        default=defaults.trainable_layers,
        help="Number of final transformer blocks to fine-tune (0 trains only the head).",
    )
    parser.add_argument(
        "--full-finetune",
        action="store_true",
        help="Fine-tune the embeddings and all encoder blocks instead of using the partial default.",
    )
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--head-learning-rate", type=float, default=defaults.head_learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--warmup-ratio", type=float, default=defaults.warmup_ratio)
    parser.add_argument("--max-length", type=int, default=defaults.max_length)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--no-class-weights", action="store_false", dest="class_weighted_loss")
    parser.add_argument("--no-amp", action="store_false", dest="use_amp")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--classifier-dropout", type=float, default=defaults.classifier_dropout)
    parser.add_argument("--no-word-segment", action="store_false", dest="word_segment")
    return parser


def main(config: Optional[TrainConfig] = None):
    config = config or TrainConfig(**vars(build_parser().parse_args()))
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if not 0 <= config.classifier_dropout < 1:
        raise ValueError("classifier_dropout must be in [0, 1)")
    if config.trainable_layers < 0:
        raise ValueError("trainable_layers must be non-negative")
    if config.learning_rate <= 0 or config.head_learning_rate <= 0:
        raise ValueError("learning rates must be positive")
    device = resolve_device(config.device)
    seed_everything(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        config.pretrained_name, use_fast=False, local_files_only=config.local_files_only
    )
    label2id = {"harmless": 0, "harmful": 1}
    model = AutoModelForSequenceClassification.from_pretrained(
        config.pretrained_name,
        num_labels=2,
        label2id=label2id,
        id2label={value: key for key, value in label2id.items()},
        classifier_dropout=config.classifier_dropout,
        local_files_only=config.local_files_only,
    )
    requested_trainable_layers = None if config.full_finetune else config.trainable_layers
    model, encoder_layer_count, encoder_parameter_ids = configure_partial_finetuning(
        model, requested_trainable_layers
    )
    if config.gradient_checkpointing:
        enable_gradient_checkpointing(model.classifier, requested_trainable_layers)
        if hasattr(model.classifier.config, "use_cache"):
            model.classifier.config.use_cache = False
    train = MemeDataset(resolve_split(config.data_dir, "train"))
    dev = MemeDataset(resolve_split(config.data_dir, "dev"))
    test = MemeDataset(resolve_split(config.data_dir, "test"))
    collator = TextCollator(
        tokenizer,
        max_length=config.max_length,
        text_transform=PhoBERTWordSegmenter() if config.word_segment else None,
    )
    train_loader = make_loader(train, config.batch_size, True, device, config.num_workers, collator)
    dev_loader = make_loader(dev, config.batch_size, False, device, config.num_workers, collator)
    test_loader = make_loader(test, config.batch_size, False, device, config.num_workers, collator)
    optimizer = torch.optim.AdamW(
        partial_finetuning_parameter_groups(
            model,
            encoder_parameter_ids,
            config.learning_rate,
            config.head_learning_rate,
            config.weight_decay,
        )
    )
    class_weights = (
        class_weights_from_labels(train.labels, device) if config.class_weighted_loss else None
    )
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(Path(config.output_dir) / "tokenizer")
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"device={device} train={len(train)} dev={len(dev)} test={len(test)} "
        f"encoder_layers={encoder_layer_count} "
        f"fine_tuning={'full' if config.full_finetune else f'top_{config.trainable_layers}'} "
        f"trainable={trainable:,}/{total_parameters:,} "
        f"({100.0 * trainable / total_parameters:.2f}%) "
        f"encoder_lr={config.learning_rate:g} head_lr={config.head_learning_rate:g}"
    )
    run_config = asdict(config)
    run_config["encoder_layer_count"] = encoder_layer_count
    run_config["trainable_parameters"] = trainable
    run_config["total_parameters"] = total_parameters
    run_config["trainable_parameter_fraction"] = trainable / total_parameters
    return fit_model(
        model,
        train_loader,
        dev_loader,
        test_loader,
        optimizer,
        config.output_dir,
        device,
        config.epochs,
        run_config=run_config,
        class_weights=class_weights,
        selection_metric="harmful_f1",
        warmup_ratio=config.warmup_ratio,
        use_scheduler=True,
        use_amp=config.use_amp,
        patience=config.patience,
    )


if __name__ == "__main__":
    main()
