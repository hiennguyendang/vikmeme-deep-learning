from __future__ import annotations

from typing import Iterable, Optional, Set

import torch
from torch import nn


def encoder_layers(base_encoder):
    """Find transformer blocks across common Hugging Face encoder layouts."""
    transformer = getattr(base_encoder, "encoder", None)
    layers = getattr(transformer, "layer", None)
    if layers is None:
        transformer = getattr(base_encoder, "transformer", None)
        layers = getattr(transformer, "layer", None)
    return layers


class PartialFineTuneClassifier(nn.Module):
    """Keep frozen encoder modules deterministic and train selected top blocks."""

    def __init__(
        self,
        classifier,
        trainable_layer_indices: Iterable[int],
        keep_frozen_encoder_eval: bool = True,
    ):
        super().__init__()
        self.classifier = classifier
        self.trainable_layer_indices = tuple(trainable_layer_indices)
        self.keep_frozen_encoder_eval = bool(keep_frozen_encoder_eval)

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.keep_frozen_encoder_eval:
            base_encoder = self.classifier.base_model
            base_encoder.eval()
            layers = encoder_layers(base_encoder)
            for index in self.trainable_layer_indices:
                layers[index].train(True)
            pooler = getattr(base_encoder, "pooler", None)
            if self.trainable_layer_indices and pooler is not None:
                pooler.train(True)
        return self

    def forward(self, **inputs):
        return self.classifier(**inputs)


def configure_partial_finetuning(classifier, trainable_layers: Optional[int]):
    """Freeze embeddings/lower blocks or unfreeze the full encoder when None is passed."""
    base_encoder = getattr(classifier, "base_model", None)
    if base_encoder is None:
        raise ValueError("Could not locate the pretrained base encoder on this model")
    layers = encoder_layers(base_encoder)
    if layers is None:
        raise ValueError("Could not locate transformer layers for partial fine-tuning")
    if trainable_layers is not None and (trainable_layers < 0 or trainable_layers > len(layers)):
        raise ValueError(
            f"trainable_layers must be between 0 and {len(layers)}, got {trainable_layers}"
        )

    full_finetuning = trainable_layers is None
    base_encoder.requires_grad_(full_finetuning)
    selected_layer_count = len(layers) if full_finetuning else trainable_layers
    first_trainable = len(layers) - selected_layer_count
    trainable_indices = range(first_trainable, len(layers))
    for index in trainable_indices:
        layers[index].requires_grad_(True)
    pooler = getattr(base_encoder, "pooler", None)
    if (full_finetuning or trainable_layers) and pooler is not None:
        pooler.requires_grad_(True)

    encoder_parameter_ids: Set[int] = {
        id(parameter)
        for index in trainable_indices
        for parameter in layers[index].parameters()
        if parameter.requires_grad
    }
    if (full_finetuning or trainable_layers) and pooler is not None:
        encoder_parameter_ids.update(
            id(parameter) for parameter in pooler.parameters() if parameter.requires_grad
        )
    if full_finetuning:
        encoder_parameter_ids.update(
            id(parameter) for parameter in base_encoder.parameters() if parameter.requires_grad
        )
    wrapped = PartialFineTuneClassifier(
        classifier,
        trainable_indices,
        keep_frozen_encoder_eval=not full_finetuning,
    )
    return wrapped, len(layers), encoder_parameter_ids


def partial_finetuning_parameter_groups(
    model,
    encoder_parameter_ids: Set[int],
    encoder_learning_rate: float,
    head_learning_rate: float,
    weight_decay: float,
):
    """Build separate encoder/head AdamW groups, excluding bias/norm decay."""
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        role = "encoder" if id(parameter) in encoder_parameter_ids else "head"
        no_decay = parameter.ndim <= 1 or name.endswith(".bias")
        groups.setdefault((role, no_decay), []).append(parameter)

    parameter_groups = []
    for (role, no_decay), parameters in groups.items():
        parameter_groups.append(
            {
                "params": parameters,
                "lr": encoder_learning_rate if role == "encoder" else head_learning_rate,
                "weight_decay": 0.0 if no_decay else float(weight_decay),
                "group_name": f"{role}_{'no_decay' if no_decay else 'decay'}",
            }
        )
    if not parameter_groups:
        raise ValueError("No trainable parameters remain after applying fine-tuning settings")
    return parameter_groups


def enable_gradient_checkpointing(classifier, trainable_layers: Optional[int]) -> None:
    """Enable checkpointing without reentrant autograd losing partial-layer grads."""
    if not hasattr(classifier, "gradient_checkpointing_enable"):
        raise ValueError("This pretrained model does not support gradient checkpointing")
    try:
        classifier.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except TypeError as exc:
        if trainable_layers is None or trainable_layers > 0:
            raise RuntimeError(
                "Partial fine-tuning with gradient checkpointing requires a Transformers "
                "version that supports gradient_checkpointing_kwargs/use_reentrant=False"
            ) from exc
        classifier.gradient_checkpointing_enable()

