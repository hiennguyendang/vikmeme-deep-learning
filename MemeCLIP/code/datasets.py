import os
import pandas as pd
import torch
import clip

from PIL import Image
from torch.utils.data import Dataset
try:
    from .configs import cfg
except ImportError:
    from configs import cfg
class Custom_Dataset(Dataset):
    def __init__(self, cfg, root_folder, dataset, label, split='train', image_size=224):
        super(Custom_Dataset, self).__init__()
        self.cfg = cfg
        self.root_folder = root_folder
        self.dataset = dataset
        self.split = split
        self.label = label

        self.image_size = image_size
        self.load_images = True

        self.info_file = cfg.info_file
        self.df = pd.read_csv(self.info_file)
        self.df = self.df[self.df['split'] == self.split].reset_index(drop=True)

        if self.label == 'target':
            self.df = self.df[self.df['hate'] == 1].reset_index(drop=True)

        float_cols = self.df.select_dtypes(float).columns
        self.df[float_cols] = self.df[float_cols].fillna(-1).astype('Int64')

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        raw_text = row.get('text')
        if raw_text is None:
            txt = ''
        elif isinstance(raw_text, (list, tuple)):
            txt = ' '.join(str(part) for part in raw_text if part is not None).strip()
        elif pd.isna(raw_text) or str(raw_text).strip().lower() in {'none', 'nan'}:
            txt = ''
        else:
            txt = str(raw_text).strip()

        image_fn = row['name']
        text = txt

        item = {
            'text': text,
            'label': row[self.label],
            'idx_meme': row['name'],
            'origin_text': txt
        }
        if self.load_images:
            # Let CLIP's own preprocessing preserve aspect ratio and apply its
            # expected resize/crop instead of stretching every meme to square.
            with Image.open(f"{self.cfg.img_folder}/{image_fn}") as image:
                item['image'] = image.convert('RGB')

        return item

class Custom_Collator(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.clip_model, self.clip_preprocess = clip.load(
            self.cfg.clip_variant,
            device=self.cfg.device,
            jit=False,
            download_root=os.environ.get("VIHARME_CLIP_CACHE_DIR"),
        )
        self.clip_model.eval()
        self.clip_model.requires_grad_(False)
        self.feature_cache = {}

    def __call__(self, batch):
        labels = torch.tensor(
            [str(item["label"]).strip().lower() == "harmful" for item in batch],
            dtype=torch.long,
        )
        ids = [str(item["idx_meme"]) for item in batch]
        missing = [index for index, sample_id in enumerate(ids) if sample_id not in self.feature_cache]
        if missing:
            if any("image" not in batch[index] for index in missing):
                raise RuntimeError("A CLIP feature is missing after image loading was disabled")
            self._cache_batch_features([batch[index] for index in missing])
        image_features, text_features = zip(*(self.feature_cache[sample_id] for sample_id in ids))
        return {
            "labels": labels,
            "idx_memes": ids,
            "image_features": torch.cat(image_features, dim=0),
            "text_features": torch.cat(text_features, dim=0),
        }

    def _cache_batch_features(self, batch):
        device = torch.device(self.cfg.device)
        pixels = torch.stack([self.clip_preprocess(item["image"]) for item in batch]).to(
            device, non_blocking=True
        )
        texts = clip.tokenize(
            [item["text"] or "" for item in batch], context_length=77, truncate=True
        ).to(device, non_blocking=True)
        with torch.inference_mode():
            image_features, text_features = self.compute_CLIP_features_without_proj(
                self.clip_model, pixels, texts
            )
        for index, item in enumerate(batch):
            self.feature_cache[str(item["idx_meme"])] = (
                image_features[index:index + 1].float().cpu(),
                text_features[index:index + 1].float().cpu(),
            )

    def release_encoder(self):
        """Release CLIP after all split embeddings have been cached on CPU."""
        self.clip_model = None
        self.clip_preprocess = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def compute_CLIP_features_without_proj(self, clip_model, img_input, text_input):
        image_features = clip_model.visual(img_input.type(clip_model.dtype))

        x = clip_model.token_embedding(text_input).type(clip_model.dtype)
        x = x + clip_model.positional_embedding.type(clip_model.dtype)
        x = x.permute(1, 0, 2)
        x = clip_model.transformer(x)
        x = x.permute(1, 0, 2)
        x = clip_model.ln_final(x).type(clip_model.dtype)
        text_features = x[torch.arange(x.shape[0], device=x.device), text_input.argmax(dim=-1)]

        return image_features, text_features


def load_dataset(cfg, split):
    dataset = Custom_Dataset(cfg = cfg, root_folder=cfg.root_dir, dataset=cfg.dataset_name, split=split,
                           image_size=cfg.image_size, label = cfg.label)

    return dataset
