from dataclasses import dataclass, field
from pathlib import Path

from baseline_common.data import default_data_dir


@dataclass
class TrainConfig:
    data_dir: Path = field(default_factory=default_data_dir)
    output_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "outputs" / "mbert_regularized")
    pretrained_name: str = "bert-base-multilingual-cased"
    # Keep the embedding and lower encoder blocks frozen on this small dataset.
    trainable_layers: int = 4
    full_finetune: bool = False
    epochs: int = 8
    batch_size: int = 16
    learning_rate: float = 2e-5
    head_learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_length: int = 256
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"
    class_weighted_loss: bool = True
    use_amp: bool = True
    gradient_checkpointing: bool = False
    local_files_only: bool = False
    patience: int = 3
    classifier_dropout: float = 0.2
