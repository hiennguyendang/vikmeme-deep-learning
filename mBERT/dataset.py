import json
from pathlib import Path
from collections import Counter
from torch.utils.data import Dataset
from typing import Dict, Iterable, List

class MemeTextDataset(Dataset):
    LABEL_TO_ID = {"harmless": 0, "harmful": 1}

    def __init__(self, annotations_file, tokenizer, max_length=256):
        self.annotations_file = Path(annotations_file)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples, self.targets = self._load_samples()
        self.label_counts = Counter(self.targets)

    def _normalize_text(self, text_field):
        if isinstance(text_field, str):
            return text_field.strip()
        if isinstance(text_field, Iterable):
            joined = " ".join(str(t) for t in text_field)
            return joined.strip()
        return ""

    def _load_samples(self):
        data = json.loads(self.annotations_file.read_text(encoding="utf-8"))
        samples: List[Dict[str, str]] = []
        targets: List[int] = []
        ignored_labels = 0
        empty_text = 0
        for entry in data:
            label_name = entry.get("label", "").strip().lower()
            if label_name not in self.LABEL_TO_ID:
                ignored_labels += 1
                continue
            text_content = self._normalize_text(entry.get("text", ""))
            if not text_content:
                empty_text += 1
                continue
            label_id = self.LABEL_TO_ID[label_name]
            samples.append({"text": text_content, "label": label_id})
            targets.append(label_id)

        if ignored_labels:
            print(f"[WARN] Skipped {ignored_labels} samples with unknown labels in {self.annotations_file.name}")
        if empty_text:
            print(f"[WARN] Skipped {empty_text} samples with empty text in {self.annotations_file.name}")
        return samples, targets

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return sample["text"], sample["label"]