import json
import sys
from pathlib import Path

import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from .datasets import Custom_Collator, load_dataset
    from .MemeCLIP import MemeCLIP, create_model
    from .configs import cfg
except ImportError:
    from datasets import Custom_Collator, load_dataset
    from MemeCLIP import MemeCLIP, create_model
    from configs import cfg
from baseline_common.metrics import classification_metrics


def _loader(dataset, cfg, collator, shuffle=False):
    use_cuda = torch.cuda.is_available()
    kwargs = {
        "dataset": dataset,
        "batch_size": cfg.batch_size,
        "shuffle": shuffle,
        "collate_fn": collator,
        "num_workers": cfg.num_workers,
        "pin_memory": use_cuda,
    }
    if cfg.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


def main(config=cfg):
    seed_everything(config.seed, workers=True)
    if config.num_workers != 0:
        raise ValueError(
            "MemeCLIP extracts CLIP embeddings inside its collator; set num_workers=0 "
            "to keep CUDA work in the main process."
        )
    if config.accelerator == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("MemeCLIP is configured for CUDA but no CUDA device is available")

    train_set = load_dataset(cfg=config, split="train")
    dev_set = load_dataset(cfg=config, split="val")
    test_set = load_dataset(cfg=config, split="test")
    if not train_set or not dev_set or not test_set:
        raise ValueError("Train, dev and test splits must all contain examples")
    if train_set.df[config.label].nunique() < 2:
        raise ValueError("Training split must contain both harmful and harmless labels")
    label_counts = train_set.df[config.label].astype(str).str.strip().str.lower().value_counts()
    harmless_count = int(label_counts.get("harmless", 0))
    harmful_count = int(label_counts.get("harmful", 0))
    if min(harmless_count, harmful_count) == 0:
        raise ValueError("Training split must contain both harmless and harmful examples")
    count_total = harmless_count + harmful_count
    config.class_weights = [
        count_total / (2 * harmless_count),
        count_total / (2 * harmful_count),
    ]

    checkpoint_dir = Path(config.checkpoint_path)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    collator = Custom_Collator(config)
    train_loader = _loader(train_set, config, collator, shuffle=True)
    dev_loader = _loader(dev_set, config, collator)
    test_loader = _loader(test_set, config, collator)

    # Materialize frozen CLIP embeddings once. Repeated epochs reuse the CPU cache,
    # and the encoder is released before the trainable classifier occupies CUDA.
    for loader in (train_loader, dev_loader, test_loader):
        for _ in loader:
            pass
    for dataset in (train_set, dev_set, test_set):
        dataset.load_images = False
    collator.release_encoder()

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename="model",
        monitor="val/harmful_f1",
        mode="max",
        save_weights_only=True,
        save_top_k=1,
        save_last=False,
    )
    early_stopping = EarlyStopping(
        monitor="val/harmful_f1", mode="max", patience=config.patience, min_delta=0.0
    )
    trainer = Trainer(
        accelerator=config.accelerator,
        devices=config.devices,
        precision=config.precision,
        max_epochs=config.max_epochs,
        callbacks=[checkpoint_callback, early_stopping],
        logger=CSVLogger(save_dir=str(config.output_dir), name="lightning_logs"),
        deterministic=False,
        benchmark=torch.cuda.is_available(),
        gradient_clip_val=1.0,
        log_every_n_steps=1,
        enable_checkpointing=True,
    )

    if config.test_only:
        checkpoint_path = Path(config.checkpoint_file)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Requested test checkpoint does not exist: {checkpoint_path}")
    else:
        config.initialize_head_from_text = True
        model = create_model(config)
        model.train_eval_loader = train_loader
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=dev_loader)
        checkpoint_path = Path(checkpoint_callback.best_model_path)
        if not checkpoint_path.is_file():
            raise RuntimeError("Training finished without a dev-selected checkpoint")

    # Loading a saved checkpoint does not need to download CLIP just to initialize
    # a classifier that will immediately be overwritten by the saved state.
    config.initialize_head_from_text = False
    best_model = MemeCLIP.load_from_checkpoint(
        str(checkpoint_path), cfg=config, map_location=config.device
    )
    best_model.to(config.device).eval()
    y_true, y_score, prediction_records = [], [], []
    with torch.inference_mode():
        for batch in test_loader:
            model_batch = {
                key: value.to(config.device, non_blocking=True)
                for key, value in batch.items()
                if torch.is_tensor(value) and key != "labels"
            }
            logits = best_model(model_batch)
            scores = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
            labels = batch["labels"].tolist()
            ids = batch["idx_memes"]
            y_true.extend(labels)
            y_score.extend(scores)
            prediction_records.extend(
                {
                    "sample_id": str(sample_id),
                    "label": "harmful" if int(label) else "harmless",
                    "prediction": "harmful" if score >= 0.5 else "harmless",
                    "harmful_probability": float(score),
                }
                for sample_id, label, score in zip(ids, labels, scores)
            )
    metrics = classification_metrics(y_true, y_score)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_history_row = None
    history_path = output_dir / "training_history.json"
    if not config.test_only and history_path.is_file():
        training_history = json.loads(history_path.read_text(encoding="utf-8"))
        if training_history:
            best_history_row = max(
                training_history,
                key=lambda row: row.get("dev", {}).get("harmful_f1", float("-inf")),
            )
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "model": "MemeCLIP",
                "checkpoint": str(checkpoint_path),
                "selection_metric": "harmful_f1",
                "best_epoch": best_history_row.get("epoch") if best_history_row else None,
                "best_dev_harmful_f1": float(checkpoint_callback.best_model_score)
                if checkpoint_callback.best_model_score is not None and not config.test_only
                else None,
                "best_dev_metrics": best_history_row.get("dev") if best_history_row else None,
                "model_settings": {
                    "clip_variant": config.clip_variant,
                    "seed": int(config.seed),
                    "batch_size": int(config.batch_size),
                    "max_epochs": int(config.max_epochs),
                    "learning_rate": float(config.lr),
                    "weight_decay": float(config.weight_decay),
                    "class_weights": list(config.class_weights),
                    "fusion_ratio": float(config.ratio),
                    "devices": config.devices,
                    "precision": config.precision,
                },
                "test_metrics": metrics,
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    (output_dir / "predictions_test.json").write_text(
        json.dumps(prediction_records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"test harmful_f1={metrics['harmful_f1']:.4f} weighted_f1={metrics['weighted_f1']:.4f}")
    return str(checkpoint_path)


if __name__ == "__main__":
    main()
