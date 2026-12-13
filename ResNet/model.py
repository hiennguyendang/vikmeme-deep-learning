import torch
import numpy as np

from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps

try:
    from .dataset import MemeDataset
except ImportError:
    from dataset import MemeDataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResizePad:
    """Resize a meme into a square canvas without cropping its text or borders."""

    def __init__(self, size=224):
        self.size = int(size)
        self.fill = tuple(round(channel * 255) for channel in IMAGENET_MEAN)
        resampling = getattr(Image, "Resampling", Image)
        self.method = resampling.BICUBIC

    def __call__(self, image):
        return ImageOps.pad(
            image,
            (self.size, self.size),
            method=self.method,
            color=self.fill,
            centering=(0.5, 0.5),
        )


def build_transforms(image_size=224):
    train_transform = transforms.Compose(
        [
            ResizePad(image_size),
            # Mild color changes preserve the text and image-text relationship.
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            ResizePad(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


class ResNet152Transfer(nn.Module):
    VALID_STRATEGIES = {"linear", "layer4", "full"}

    def __init__(self, backbone, finetune_strategy="layer4"):
        super().__init__()
        if finetune_strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"finetune_strategy must be one of {sorted(self.VALID_STRATEGIES)}")
        self.backbone = backbone
        self.finetune_strategy = finetune_strategy
        self.backbone.requires_grad_(False)
        self.backbone.fc.requires_grad_(True)
        if finetune_strategy in {"layer4", "full"}:
            self.backbone.layer4.requires_grad_(True)
        if finetune_strategy == "full":
            self.backbone.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        # Keep BatchNorm running statistics fixed for small batches. Parameters
        # in the selected blocks still receive gradients while modules are in eval.
        self.backbone.eval()
        self.backbone.fc.train(mode)
        return self

    def forward(self, images):
        return self.backbone(images)


def build_model(num_classes, pretrained=True, weights_name="DEFAULT", finetune_strategy="layer4"):
    weights = None
    if pretrained:
        try:
            weights = getattr(models.ResNet152_Weights, weights_name)
        except AttributeError:
            weights = models.ResNet152_Weights.IMAGENET1K_V1
    backbone = models.resnet152(weights=weights)
    in_features = backbone.fc.in_features
    backbone.fc = nn.Linear(in_features, num_classes)
    model = ResNet152Transfer(backbone, finetune_strategy=finetune_strategy)
    model.pretrained_weight_name = str(weights) if weights is not None else None
    return model


def compute_class_weights(train_dataset):
    counts = np.array(
        [train_dataset.label_counts.get(cls_id, 1) for cls_id in range(len(MemeDataset.LABEL_TO_ID))],
        dtype=np.float32,
    )
    counts[counts == 0] = 1.0
    weight_values = counts.sum() / (len(counts) * counts)
    return torch.tensor(weight_values, dtype=torch.float32)

