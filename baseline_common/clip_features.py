from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, List, Mapping, Tuple, Union

import torch
import torch.nn.functional as F

from .data import ImageCollator, MemeDataset, make_loader, resolve_split


def _cache_path(image_dir: Path, split: str, variant: str, samples, normalize: bool) -> Path:
    digest = hashlib.sha256()
    digest.update(variant.encode("utf-8"))
    digest.update(b"normalized" if normalize else b"raw")
    for sample in samples:
        image = image_dir / sample["image_name"]
        stat = image.stat()
        digest.update(f"{sample['sample_id']}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8"))
    key = digest.hexdigest()[:20]
    safe_variant = variant.replace("/", "_").replace("\\", "_")
    cache_root = Path(
        os.environ.get(
            "VIHARME_CACHE_DIR",
            str(Path.home() / ".cache" / "viharme"),
        )
    )
    return cache_root / "clip_features" / f"{split}_{safe_variant}_{key}.pt"


def extract_clip_features_for_splits(
    data_dir: Union[Path, str],
    image_dir: Union[Path, str],
    splits: Tuple[str, ...],
    variant: str,
    batch_size: int,
    device: torch.device,
    num_workers: int = 0,
    normalize: bool = True,
) -> Dict[str, Tuple[torch.Tensor, List[str]]]:
    """Extract frozen CLIP image vectors once and cache each split outside the repo."""
    try:
        import clip
    except ImportError as exc:
        raise ImportError(
            "The CLIP image baseline needs OpenAI CLIP. Install it with "
            "pip install git+https://github.com/openai/CLIP.git"
        ) from exc

    data_dir, image_dir = Path(data_dir), Path(image_dir)
    datasets = {
        split: MemeDataset(
            resolve_split(data_dir, split), image_dir=image_dir, load_images=True
        )
        for split in splits
    }
    caches = {
        split: _cache_path(image_dir, split, variant, dataset.samples, normalize)
        for split, dataset in datasets.items()
    }
    results: Dict[str, Tuple[torch.Tensor, List[str]]] = {}
    pending = []
    for split, dataset in datasets.items():
        cache = caches[split]
        expected_ids = [sample["sample_id"] for sample in dataset.samples]
        if cache.is_file():
            try:
                cached = torch.load(cache, map_location="cpu", weights_only=True)
            except TypeError:
                cached = torch.load(cache, map_location="cpu")
            if cached.get("sample_ids") == expected_ids and len(cached.get("features", [])) == len(dataset):
                results[split] = (cached["features"].float().cpu(), expected_ids)
                continue
        pending.append(split)
    if not pending:
        return results

    model, preprocess = clip.load(
        variant,
        device=str(device),
        jit=False,
        download_root=os.environ.get("VIHARME_CLIP_CACHE_DIR"),
    )
    model.eval()
    model.requires_grad_(False)
    for split in pending:
        dataset = datasets[split]
        dataset.transform = preprocess
        loader = make_loader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            device=device,
            num_workers=num_workers,
            collate_fn=ImageCollator(),
        )
        feature_batches, ids = [], []
        with torch.inference_mode():
            for batch in loader:
                images = batch["images"].to(device, non_blocking=True)
                vectors = model.encode_image(images)
                vectors = vectors.float()
                if normalize:
                    vectors = F.normalize(vectors, dim=-1)
                feature_batches.append(vectors.cpu())
                ids.extend(batch["sample_ids"])
        features = torch.cat(feature_batches, dim=0)
        cache = caches[split]
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"features": features, "sample_ids": ids}, cache)
        results[split] = (features, ids)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def feature_map(features: torch.Tensor, sample_ids) -> Dict[str, torch.Tensor]:
    if len(features) != len(sample_ids):
        raise ValueError("Feature and sample ID counts differ")
    return {str(sample_id): features[index] for index, sample_id in enumerate(sample_ids)}
