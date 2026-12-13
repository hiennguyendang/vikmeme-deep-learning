from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "sample-data"
RUN_DIR = Path(__file__).resolve().parent / "output"


class Config:
    model_name = "Qwen/Qwen3-VL-8B-Instruct"
    model_revision = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    data_dir = DATA_DIR
    img_dir = DATA_DIR / "images"
    train_path = DATA_DIR / "train.json"
    dev_path = DATA_DIR / "dev.json"
    test_path = DATA_DIR / "test.json"
    output_path = RUN_DIR / "predictions.json"
    performance_path = RUN_DIR / "performance.json"
    device = "auto"
    local_files_only = False
    min_pixels = 256 * 28 * 28
    max_pixels = 1280 * 28 * 28
    max_new_tokens = 160
    max_retries = 3
    shots_per_class = 0
    seed = 42


cfg = Config()
