import os
from pathlib import Path

import torch
from yacs.config import CfgNode

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "sample-data"
OUTPUT_DIR = Path(
    os.environ.get(
        "VIHARME_MEMECLIP_OUTPUT_DIR",
        str(Path(__file__).resolve().parents[1] / "outputs"),
    )
)

cfg = CfgNode()
cfg.root_dir = str(DATA_DIR)
cfg.img_folder = str(DATA_DIR / "images")
cfg.info_file = str(DATA_DIR / "memeclip.csv")
cfg.checkpoint_path = str(OUTPUT_DIR / "checkpoints")
cfg.checkpoint_file = str(Path(cfg.checkpoint_path) / "model.ckpt")
cfg.output_dir = str(OUTPUT_DIR)

cfg.clip_variant = "ViT-L/14"
cfg.dataset_name = "ViHarMe"
cfg.name = "MemeCLIP"
cfg.label = "label"
cfg.seed = 42
cfg.test_only = False
cfg.initialize_head_from_text = True
cfg.class_weights = None
cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
cfg.accelerator = "gpu" if torch.cuda.is_available() else "cpu"
cfg.devices = [0] if torch.cuda.is_available() else 1
cfg.precision = "bf16-mixed" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
    "16-mixed" if torch.cuda.is_available() else "32-true"
)

cfg.class_names = ["harmless", "harmful"]
cfg.batch_size = 16
cfg.image_size = 224
cfg.num_mapping_layers = 1
cfg.unmapped_dim = 768
cfg.map_dim = 1024
cfg.num_pre_output_layers = 1
cfg.drop_probs = [0.1, 0.4, 0.2]
cfg.lr = 1e-4
cfg.max_epochs = 10
cfg.ratio = 0.2
cfg.weight_decay = 1e-4
cfg.num_classes = len(cfg.class_names)
cfg.scale = 30
cfg.num_workers = 0
cfg.patience = 5
