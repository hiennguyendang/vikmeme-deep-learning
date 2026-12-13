from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import classification_metrics


def adamw_parameter_groups(model, weight_decay: float):
    """Keep bias and normalization parameters out of decoupled weight decay."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay), "group_name": "decay"})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "group_name": "no_decay"})
    return groups


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    return device


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cuda_amp_dtype(device: torch.device, enabled: bool = True):
    if device.type != "cuda" or not enabled:
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _autocast(device: torch.device, dtype, enabled: bool):
    if device.type == "cuda" and enabled and dtype is not None:
        return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)
    return nullcontext()


def _move_batch(batch: Mapping[str, Any], device: torch.device, channels_last: bool):
    labels = batch["labels"].to(device, non_blocking=True)
    sample_ids = batch.get("sample_ids", [])
    inputs: Dict[str, Any] = {}
    for key, value in batch.items():
        if key in ("labels", "sample_ids", "sample_id", "text", "image_name"):
            continue
        if torch.is_tensor(value):
            if channels_last and value.ndim == 4:
                inputs[key] = value.to(
                    device, non_blocking=True, memory_format=torch.channels_last
                )
            else:
                inputs[key] = value.to(device, non_blocking=True)
        else:
            inputs[key] = value
    return inputs, labels, sample_ids


def _logits(output):
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, Mapping) and "logits" in output:
        return output["logits"]
    if torch.is_tensor(output):
        return output
    raise TypeError("Model forward must return logits or an object with .logits")


def _scores_to_records(y_true, scores, sample_ids, threshold):
    pred = (scores >= threshold).astype(np.int64)
    return [
        {
            "sample_id": str(sample_id),
            "label": "harmful" if int(label) else "harmless",
            "prediction": "harmful" if int(prediction) else "harmless",
            "harmful_probability": float(score),
        }
        for sample_id, label, prediction, score in zip(sample_ids, y_true, pred, scores)
    ]


@torch.inference_mode()
def evaluate_model(
    model,
    loader,
    device: torch.device,
    threshold: float = 0.5,
    use_amp: bool = True,
    amp_dtype=None,
    channels_last: bool = False,
) -> Tuple[Dict[str, Any], list]:
    model.eval()
    y_true, y_score, sample_ids = [], [], []
    losses, n_seen = 0.0, 0
    for batch in loader:
        inputs, labels, ids = _move_batch(batch, device, channels_last)
        with _autocast(device, amp_dtype, use_amp):
            logits = _logits(model(**inputs))
            loss = F.cross_entropy(logits.float(), labels)
        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        losses += float(loss.item()) * labels.size(0)
        n_seen += labels.size(0)
        y_true.extend(labels.detach().cpu().tolist())
        y_score.extend(probs.detach().cpu().tolist())
        sample_ids.extend([str(x) for x in ids])
    metrics = classification_metrics(y_true, y_score, threshold=threshold)
    metrics["loss"] = losses / max(1, n_seen)
    return metrics, _scores_to_records(y_true, np.asarray(y_score), sample_ids, threshold)


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    temp.replace(path)


def _cpu_state_dict(model) -> Dict[str, torch.Tensor]:
    return {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}


def _safe_config(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _safe_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_config(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _make_scheduler(optimizer, total_steps: int, warmup_ratio: float):
    if total_steps <= 0:
        return None
    warmup_steps = int(total_steps * max(0.0, min(1.0, warmup_ratio)))

    def scale(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        remaining = total_steps - step
        return max(0.0, float(remaining) / float(max(1, total_steps - warmup_steps)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def fit_model(
    model,
    train_loader,
    dev_loader,
    test_loader,
    optimizer,
    output_dir: Union[Path, str],
    device: torch.device,
    epochs: int,
    run_config: Optional[Mapping[str, Any]] = None,
    class_weights: Optional[torch.Tensor] = None,
    threshold: float = 0.5,
    selection_metric: str = "harmful_f1",
    warmup_ratio: float = 0.0,
    use_scheduler: bool = False,
    use_amp: bool = True,
    channels_last: bool = False,
    grad_clip_norm: float = 1.0,
    patience: Optional[int] = None,
    train_eval_loader=None,
) -> Dict[str, Any]:
    """Train, select only on dev, restore the best state, then evaluate test once."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        if channels_last:
            model.to(memory_format=torch.channels_last)
    model.to(device)
    amp_dtype = cuda_amp_dtype(device, use_amp)
    amp_on = device.type == "cuda" and use_amp
    scaler = torch.cuda.amp.GradScaler(enabled=amp_on and amp_dtype == torch.float16)
    total_steps = len(train_loader) * epochs
    scheduler = _make_scheduler(optimizer, total_steps, warmup_ratio) if use_scheduler else None
    loss_weights = class_weights.to(device) if class_weights is not None else None
    history = []
    best_value = -math.inf
    best_epoch = 0
    bad_epochs = 0
    checkpoint_path = output_dir / "best.pt"
    config_payload = _safe_config(dict(run_config or {}))
    config_payload.update({"epochs_requested": int(epochs), "threshold": float(threshold)})

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_seen = 0
        for batch in train_loader:
            inputs, labels, _ = _move_batch(batch, device, channels_last)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, amp_dtype, amp_on):
                logits = _logits(model(**inputs))
                loss = F.cross_entropy(logits.float(), labels, weight=loss_weights)
            scaler.scale(loss).backward()
            if grad_clip_norm and grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip_norm
                )
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            total_loss += float(loss.detach().item()) * labels.size(0)
            n_seen += labels.size(0)

        train_metrics, _ = evaluate_model(
            model,
            train_eval_loader if train_eval_loader is not None else train_loader,
            device,
            threshold,
            amp_on,
            amp_dtype,
            channels_last,
        )
        train_metrics["optimization_loss"] = total_loss / max(1, n_seen)
        dev_metrics, _ = evaluate_model(
            model, dev_loader, device, threshold, amp_on, amp_dtype, channels_last
        )
        row = {
            "epoch": epoch,
            "train": train_metrics,
            "dev": dev_metrics,
            "learning_rate": [float(group["lr"]) for group in optimizer.param_groups],
            "epoch_seconds": float(time.perf_counter() - epoch_started),
        }
        history.append(row)
        value = dev_metrics.get(selection_metric)
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"Selection metric {selection_metric!r} is not finite on dev")
        print(
            f"epoch={epoch}/{epochs} train_loss={train_metrics['loss']:.4f} "
            f"optimization_loss={train_metrics['optimization_loss']:.4f} "
            f"dev_loss={dev_metrics['loss']:.4f} dev_harmful_f1={dev_metrics['harmful_f1']:.4f} "
            f"dev_macro_f1={dev_metrics['macro_f1']:.4f} dev_weighted_f1={dev_metrics['weighted_f1']:.4f}"
        )
        if float(value) > best_value:
            best_value = float(value)
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": _cpu_state_dict(model),
                    "epoch": best_epoch,
                    "selection_metric": selection_metric,
                    "selection_value": best_value,
                    "dev_metrics": dev_metrics,
                    "config": config_payload,
                },
                checkpoint_path,
            )
        else:
            bad_epochs += 1
        _atomic_json(output_dir / "training_history.json", history)
        if patience is not None and bad_epochs >= patience:
            print(f"early stopping: no dev improvement for {patience} epochs")
            break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training did not produce a best checkpoint")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, predictions = evaluate_model(
        model, test_loader, device, threshold, amp_on, amp_dtype, channels_last
    )
    summary = {
        "best_epoch": best_epoch,
        "selection_metric": selection_metric,
        "best_dev_value": best_value,
        "best_dev_metrics": checkpoint["dev_metrics"],
        "test_metrics": test_metrics,
        "config": config_payload,
    }
    _atomic_json(output_dir / "metrics.json", summary)
    _atomic_json(output_dir / "predictions_test.json", predictions)
    print(
        f"test harmful_p={test_metrics['harmful_precision']:.4f} "
        f"harmful_r={test_metrics['harmful_recall']:.4f} "
        f"harmful_f1={test_metrics['harmful_f1']:.4f} "
        f"macro_f1={test_metrics['macro_f1']:.4f} weighted_f1={test_metrics['weighted_f1']:.4f}"
    )
    return summary
