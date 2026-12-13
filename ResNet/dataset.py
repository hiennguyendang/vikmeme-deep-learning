import json

from PIL import Image
from pathlib import Path
from typing import Dict, List
from collections import Counter
from torch.utils.data import DataLoader, Dataset

class MemeDataset(Dataset):
    LABEL_TO_ID = {"harmless": 0, "harmful": 1}

    def __init__(self, annotations_file, image_root, transform=None):
        self.annotations_file = Path(annotations_file)
        self.image_root = Path(image_root)
        self.transform = transform
        self.samples, self.targets = self._load_samples()
        self.label_counts = Counter(self.targets)

    def _load_samples(self):
        data = json.loads(self.annotations_file.read_text(encoding="utf-8"))
        samples: List[Dict] = []
        targets: List[int] = []
        missing_images = 0
        ignored_labels = 0
        for entry in data:
            image_path = self.image_root / entry["image"]
            label_name = entry["label"].strip().lower()
            if label_name not in self.LABEL_TO_ID:
                ignored_labels += 1
                continue
            if not image_path.exists():
                missing_images += 1
                continue
            label_id = self.LABEL_TO_ID[label_name]
            samples.append({"image_path": image_path, "label": label_id})
            targets.append(label_id)
        if missing_images:
            print(
                f"[WARN] Skipped {missing_images} samples without images in "
                f"{self.annotations_file.name}"
            )
        if ignored_labels:
            print(
                f"[WARN] Skipped {ignored_labels} samples with unknown labels "
                f"in {self.annotations_file.name}"
            )
        return samples, targets

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, sample["label"]