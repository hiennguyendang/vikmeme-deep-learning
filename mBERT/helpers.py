import torch
import random
import numpy as np
import matplotlib.pyplot as plt

from typing import List
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baseline_common.metrics import classification_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_collate_fn(tokenizer, max_length):
    def collate(batch):
        texts, labels = zip(*batch)
        encodings = tokenizer(list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        encodings["labels"] = torch.tensor(labels, dtype=torch.long)
        return encodings
    return collate


def run_epoch(model, loader, device, train=False, optimizer=None, scheduler=None):
    if train and optimizer is None:
        raise ValueError("Optimizer must be provided when train=True.")
    model.train(mode=train)
    total_loss = 0.0
    total_samples = 0
    total_correct = 0
    prob_buffer: List[torch.Tensor] = []
    target_buffer: List[torch.Tensor] = []
    pred_buffer: List[torch.Tensor] = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["labels"]
        if train:
            optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        logits = outputs.logits
        total_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        probs = torch.softmax(logits, dim=1)[:, 1]
        prob_buffer.append(probs.detach().cpu())
        target_buffer.append(labels.detach().cpu())
        pred_buffer.append(preds.detach().cpu())
    avg_loss = total_loss / max(1, total_samples)
    accuracy = total_correct / max(1, total_samples)
    all_targets = torch.cat(target_buffer).numpy() if target_buffer else np.array([])
    if prob_buffer:
        all_probs = torch.cat(prob_buffer).numpy()
        metrics = classification_metrics(all_targets, all_probs)
        return (
            avg_loss,
            metrics["accuracy"],
            metrics["harmful_roc_auc"],
            metrics["weighted_precision"],
            metrics["weighted_recall"],
            metrics["weighted_f1"],
        )
    return avg_loss, accuracy, float("nan"), float("nan"), float("nan"), float("nan")


def visualize_history(history, output_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("mBERT Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.plot(epochs, history["val_auc"], label="Val AUC")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("mBERT Metrics")
    plt.legend()
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"[INFO] Training curves saved to {output_path}")


def validate_split_sizes(config, train_dataset, val_dataset, test_dataset):
    expected = config.expected_sizes or {}
    for split_name, dataset in [
        ("train", train_dataset),
        ("val", val_dataset),
        ("test", test_dataset),
    ]:
        if split_name not in expected:
            continue
        size = len(dataset)
        target = expected[split_name]
        if size != target:
            print(
                f"[WARN] {split_name} split has {size} samples (expected {target}). "
                "Please double-check annotation files."
            )
        else:
            print(f"[INFO] Verified {split_name} split size = {size}")

