from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baseline_common.data import (
    ImageCollator,
    MemeDataset,
    class_weights_from_labels,
    default_data_dir,
    make_loader,
    resolve_split,
)
from baseline_common.training import fit_model, resolve_device, seed_everything
try:
    from .model import build_model, build_transforms
except ImportError:
    from model import build_model, build_transforms


def build_parser():
    parser = argparse.ArgumentParser(description="Train the ResNet-152 image-only baseline.")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--image-dir", type=Path, default=default_data_dir() / "images")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--backbone-learning-rate", type=float, default=None)
    parser.add_argument("--finetune-strategy", choices=("linear", "layer4", "full"), default="layer4")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-pretrained", action="store_false", dest="pretrained")
    parser.add_argument("--weights-name", default="DEFAULT")
    parser.add_argument("--no-class-weights", action="store_false", dest="class_weighted_loss")
    parser.add_argument("--no-amp", action="store_false", dest="use_amp")
    parser.add_argument("--patience", type=int, default=5)
    return parser


def main(
    annotation_dir=None,
    image_dir=None,
    epochs=30,
    batch_size=16,
    learning_rate=1e-3,
    weight_decay=1e-4,
    num_workers=0,
    seed=42,
    pretrained=True,
    figure_path=None,
    device="auto",
    output_dir=None,
    weights_name="DEFAULT",
    class_weighted_loss=True,
    use_amp=True,
    patience=5,
    finetune_strategy="layer4",
    backbone_learning_rate=None,
    warmup_ratio=0.05,
):
    # Keep the old programmatic argument names; the CLI is parsed only in __main__.
    annotation_dir = Path(annotation_dir or default_data_dir())
    image_dir = Path(image_dir or (annotation_dir / "images"))
    output_dir = Path(
        output_dir
        or (Path(__file__).resolve().parent / "outputs" / f"resnet152_{finetune_strategy}")
    )
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if finetune_strategy not in {"linear", "layer4", "full"}:
        raise ValueError("finetune_strategy must be linear, layer4 or full")
    if learning_rate <= 0 or weight_decay < 0 or not 0 <= warmup_ratio <= 1:
        raise ValueError("learning rates must be positive, weight_decay non-negative, warmup_ratio in [0, 1]")

    device_obj = resolve_device(device)
    seed_everything(seed)
    train_transform, eval_transform = build_transforms()
    train = MemeDataset(
        resolve_split(annotation_dir, "train"), image_dir, train_transform, load_images=True
    )
    train_eval = MemeDataset(
        resolve_split(annotation_dir, "train"), image_dir, eval_transform, load_images=True
    )
    dev = MemeDataset(
        resolve_split(annotation_dir, "dev"), image_dir, eval_transform, load_images=True
    )
    test = MemeDataset(
        resolve_split(annotation_dir, "test"), image_dir, eval_transform, load_images=True
    )
    train_loader = make_loader(
        train, batch_size, True, device_obj, num_workers, ImageCollator()
    )
    train_eval_loader = make_loader(
        train_eval, batch_size, False, device_obj, num_workers, ImageCollator()
    )
    dev_loader = make_loader(
        dev, batch_size, False, device_obj, num_workers, ImageCollator()
    )
    test_loader = make_loader(
        test, batch_size, False, device_obj, num_workers, ImageCollator()
    )
    model = build_model(
        num_classes=2,
        pretrained=pretrained,
        weights_name=weights_name,
        finetune_strategy=finetune_strategy,
    )
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_parameters = sum(p.numel() for p in model.parameters())
    if backbone_learning_rate is None:
        backbone_learning_rate = learning_rate * 0.1
    if backbone_learning_rate <= 0:
        raise ValueError("backbone_learning_rate must be positive")
    parameter_groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        group_name = "head" if name.startswith("backbone.fc.") else "backbone"
        no_decay = parameter.ndim <= 1 or name.endswith(".bias")
        key = (group_name, no_decay)
        parameter_groups.setdefault(key, []).append(parameter)
    optimizer_groups = []
    for (group_name, no_decay), parameters in parameter_groups.items():
        optimizer_groups.append(
            {
                "params": parameters,
                "lr": learning_rate if group_name == "head" else backbone_learning_rate,
                "weight_decay": 0.0 if no_decay else weight_decay,
                "group_name": f"{group_name}_{'no_decay' if no_decay else 'decay'}",
            }
        )
    optimizer = torch.optim.AdamW(optimizer_groups)
    class_weights = (
        class_weights_from_labels(train.labels, device_obj) if class_weighted_loss else None
    )
    config = {
        "model": "resnet152",
        "annotation_dir": str(annotation_dir),
        "image_dir": str(image_dir),
        "weights_name": getattr(model, "pretrained_weight_name", None),
        "pretrained": pretrained,
        "finetune_strategy": finetune_strategy,
        "trainable_parameters": trainable_parameters,
        "total_parameters": total_parameters,
        "trainable_parameter_fraction": trainable_parameters / total_parameters,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "backbone_learning_rate": backbone_learning_rate,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "seed": seed,
        "class_weighted_loss": class_weighted_loss,
    }
    print(
        f"device={device_obj} train={len(train)} dev={len(dev)} test={len(test)} "
        f"weights={config['weights_name']} strategy={finetune_strategy} "
        f"trainable={trainable_parameters:,}/{total_parameters:,} "
        f"({100.0 * trainable_parameters / total_parameters:.2f}%) "
        f"backbone_lr={backbone_learning_rate:g} head_lr={learning_rate:g}"
    )
    return fit_model(
        model,
        train_loader,
        dev_loader,
        test_loader,
        optimizer,
        output_dir,
        device_obj,
        epochs,
        run_config=config,
        class_weights=class_weights,
        train_eval_loader=train_eval_loader,
        selection_metric="harmful_f1",
        warmup_ratio=warmup_ratio,
        use_scheduler=True,
        use_amp=use_amp,
        channels_last=True,
        patience=patience,
    )


if __name__ == "__main__":
    args = build_parser().parse_args()
    main(
        annotation_dir=args.data_dir,
        image_dir=args.image_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=args.pretrained,
        device=args.device,
        output_dir=args.output_dir,
        weights_name=args.weights_name,
        class_weighted_loss=args.class_weighted_loss,
        use_amp=args.use_amp,
        patience=args.patience,
        finetune_strategy=args.finetune_strategy,
        backbone_learning_rate=args.backbone_learning_rate,
        warmup_ratio=args.warmup_ratio,
    )
