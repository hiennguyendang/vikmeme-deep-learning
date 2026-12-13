import importlib.util

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


def load_model_and_processor(
    model_name,
    revision=None,
    local_files_only=False,
    min_pixels=None,
    max_pixels=None,
):
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        device_map = "auto"
        attention = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"
    else:
        dtype = torch.float32
        device_map = None
        attention = "sdpa"

    kwargs = {
        "dtype": dtype,
        "revision": revision,
        "local_files_only": local_files_only,
        "attn_implementation": attention,
    }
    if device_map:
        kwargs["device_map"] = device_map
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
    except (ImportError, RuntimeError, ValueError) as exc:
        if attention != "flash_attention_2":
            raise
        # FlashAttention can be unavailable or incompatible with a specific CUDA build.
        kwargs["attn_implementation"] = "sdpa"
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_name, **kwargs)
    model.eval()
    processor_kwargs = {
        "revision": revision,
        "local_files_only": local_files_only,
    }
    if min_pixels is not None:
        processor_kwargs["min_pixels"] = min_pixels
    if max_pixels is not None:
        processor_kwargs["max_pixels"] = max_pixels
    processor = AutoProcessor.from_pretrained(model_name, **processor_kwargs)
    return model, processor
