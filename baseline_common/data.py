from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

LABEL_TO_ID = {"harmless": 0, "harmful": 1}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
SPLITS = ("train", "dev", "test")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_data_dir() -> Path:
    return repo_root() / "sample-data"


def resolve_split(data_dir: Union[Path, str], split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
    path = Path(data_dir) / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {split} annotations: {path}")
    return path


def normalize_text(value: Any) -> str:
    """Normalize OCR text without dropping memes that have no OCR text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Iterable) and not isinstance(value, (bytes, Mapping)):
        return " ".join(str(part).strip() for part in value if part is not None).strip()
    return str(value).strip()


class MemeDataset(Dataset):
    """Validated ViHarMe JSON dataset; empty OCR text is retained as an empty string."""

    def __init__(
        self,
        annotation_file: Union[Path, str],
        image_dir: Optional[Union[Path, str]] = None,
        transform: Optional[Callable] = None,
        load_images: bool = False,
    ):
        self.annotation_file = Path(annotation_file)
        self.image_dir = Path(image_dir) if image_dir is not None else None
        self.transform = transform
        self.load_images = load_images
        if load_images and self.image_dir is None:
            raise ValueError("image_dir is required when load_images=True")
        raw = json.loads(self.annotation_file.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"Expected a JSON array in {self.annotation_file}")
        self.samples: List[Dict[str, Any]] = []
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError(f"Record {index} in {self.annotation_file} is not an object")
            label = str(item.get("label", "")).strip().lower()
            if label not in LABEL_TO_ID:
                raise ValueError(f"Record {index} has invalid label {label!r}")
            image_name = item.get("image") or item.get("name")
            if not image_name:
                raise ValueError(f"Record {index} has no image/name field")
            sample_id = str(item.get("id") or image_name)
            self.samples.append({
                "sample_id": sample_id,
                "image_name": str(image_name),
                "text": normalize_text(item.get("text", "")),
                "label": LABEL_TO_ID[label],
                "raw": item,
            })
        if not self.samples:
            raise ValueError(f"No valid records found in {self.annotation_file}")
        if load_images:
            missing = [s["image_name"] for s in self.samples if not (self.image_dir / s["image_name"]).is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} images listed by {self.annotation_file} are missing under "
                    f"{self.image_dir}; first missing: {missing[0]}"
                )

    @property
    def labels(self) -> List[int]:
        return [int(sample["label"]) for sample in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        item = {
            "sample_id": sample["sample_id"],
            "image_name": sample["image_name"],
            "text": sample["text"],
            "labels": sample["label"],
        }
        if self.load_images:
            image_path = self.image_dir / sample["image_name"]
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                item["images"] = self.transform(image) if self.transform else image.copy()
        return item


class TextCollator:
    def __init__(self, tokenizer, max_length: int = 256, text_transform: Optional[Callable] = None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_transform = text_transform
        # PhoBERT word segmentation is CPU-bound and deterministic. Cache its
        # results so each epoch does not segment the same OCR text again.
        self._transformed_text_cache: Dict[str, str] = {}

    def _prepare_text(self, text: str) -> str:
        if self.text_transform is None:
            return text
        if text not in self._transformed_text_cache:
            self._transformed_text_cache[text] = self.text_transform(text)
        return self._transformed_text_cache[text]

    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        encoded = self.tokenizer(
            [self._prepare_text(item["text"]) for item in batch],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["labels"] for item in batch], dtype=torch.long)
        encoded["sample_ids"] = [item["sample_id"] for item in batch]
        return dict(encoded)


class PhoBERTWordSegmenter:
    """Lazy Underthesea adapter; picklable for Windows DataLoader workers."""

    def __call__(self, text: str) -> str:
        if not text.strip():
            return ""
        try:
            from underthesea import word_tokenize
        except ImportError as exc:
            raise ImportError(
                "PhoBERT expects Vietnamese word-segmented text. Install underthesea."
            ) from exc
        return word_tokenize(text, format="text")


class ImageCollator:
    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        images = [item["images"] for item in batch]
        if not all(torch.is_tensor(image) for image in images):
            raise TypeError("Image transform must return tensors")
        return {
            "images": torch.stack(images),
            "labels": torch.tensor([item["labels"] for item in batch], dtype=torch.long),
            "sample_ids": [item["sample_id"] for item in batch],
        }


class FeatureDataset(Dataset):
    def __init__(self, features: torch.Tensor, labels: Sequence[int], sample_ids: Sequence[str]):
        if len(features) != len(labels) or len(labels) != len(sample_ids):
            raise ValueError("Features, labels and sample IDs must have the same length")
        self.features = features.float().cpu()
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.sample_ids = list(sample_ids)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {
            "image_features": self.features[index],
            "labels": self.labels[index],
            "sample_ids": self.sample_ids[index],
        }


class FusionDataset(Dataset):
    def __init__(self, base: MemeDataset, feature_by_id: Mapping[str, torch.Tensor]):
        self.base = base
        self.feature_by_id = feature_by_id
        missing = [s["sample_id"] for s in base.samples if s["sample_id"] not in feature_by_id]
        if missing:
            raise KeyError(f"CLIP feature cache is missing {len(missing)} samples; first: {missing[0]}")

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.base.samples[index]
        return {
            "sample_id": sample["sample_id"],
            "text": sample["text"],
            "labels": sample["label"],
            "image_features": self.feature_by_id[sample["sample_id"]],
        }


class FusionCollator(TextCollator):
    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        encoded = super().__call__(batch)
        encoded["image_features"] = torch.stack([item["image_features"] for item in batch]).float()
        return encoded


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    num_workers: int = 0,
    collate_fn: Optional[Callable] = None,
) -> DataLoader:
    kwargs: Dict[str, Any] = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_fn,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


def class_weights_from_labels(labels: Sequence[int], device: torch.device) -> torch.Tensor:
    counts = torch.bincount(torch.as_tensor(labels, dtype=torch.long), minlength=2).float()
    if torch.any(counts == 0):
        raise ValueError(f"Training split must contain both labels; counts={counts.tolist()}")
    return (counts.sum() / (2.0 * counts)).to(device)
