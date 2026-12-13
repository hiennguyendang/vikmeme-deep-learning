import json
from copy import deepcopy
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info

from prompts import format_modality_prompt, system_prompt

VALID_LABELS = {"harmful", "harmless"}
VALID_TYPES = {
    "regionalism", "racism", "ableism", "sexist", "body-shaming",
    "religious-offense", "propaganda", "sexual", "self-harm", "violence", "general-offense",
}
VALID_TARGETS = {"individual", "organization", "community", "local", "society"}


def _ocr_text(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(str(part).strip() for part in value if part is not None).strip()
    return str(value).strip()


def _sample_message(image_dir, sample, ocr_text, modality):
    image_name = sample.get("image") or sample.get("name")
    if not image_name:
        raise ValueError("Sample is missing its image filename")
    image_path = Path(image_dir) / str(image_name)
    if modality != "text_only" and not image_path.is_file():
        raise FileNotFoundError(f"Meme image does not exist: {image_path}")
    content = []
    if modality != "text_only":
        content.append({"type": "image", "image": str(image_path)})
    content.append({"type": "text", "text": format_modality_prompt(ocr_text, modality)})
    return {
        "role": "user",
        "content": content,
    }


def _example_answer(sample):
    label = str(sample.get("label", "harmless")).strip().lower()
    if label not in VALID_LABELS:
        raise ValueError(f"Few-shot example has invalid label {label!r}")
    harm_type = sample.get("type") if label == "harmful" else None
    target = sample.get("target") if label == "harmful" else None
    return json.dumps(
        {
            "label": label,
            "type": harm_type,
            "target": target,
            "description": "Ví dụ gán nhãn từ tập train.",
        },
        ensure_ascii=False,
    )


def get_template_messages(sample, img_dir, examples=None, modality="multimodal"):
    if modality not in {"multimodal", "image_only", "text_only"}:
        raise ValueError(f"Unsupported modality: {modality}")
    system = system_prompt
    if modality == "image_only":
        system += "\n\nFor this experiment, use visible image evidence only; ignore OCR."
    elif modality == "text_only":
        system += "\n\nFor this experiment, use OCR text only; do not infer visual evidence."
    messages = [{"role": "system", "content": system}]
    for example in examples or []:
        example_ocr = _ocr_text(example.get("text"))
        messages.append(_sample_message(img_dir, example, example_ocr, modality))
        messages.append({"role": "assistant", "content": _example_answer(example)})
    ocr_text = _ocr_text(sample.get("text"))
    messages.append(_sample_message(img_dir, sample, ocr_text, modality))
    return messages


def parse_generated_json(text):
    decoder = json.JSONDecoder()
    start = text.find("{")
    if start < 0:
        raise ValueError("Model output contains no JSON object")
    try:
        obj, _ = decoder.raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model did not return valid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Model JSON output must be an object")
    label = str(obj.get("label", "")).strip().lower()
    if label not in VALID_LABELS:
        raise ValueError(f"Model output has invalid label {label!r}")
    harm_type = obj.get("type")
    target = obj.get("target")
    if isinstance(harm_type, str):
        harm_type = harm_type.strip().lower().replace("religous-offense", "religious-offense")
    if isinstance(target, str):
        target = target.strip().lower()
    if label == "harmless":
        harm_type = None
        target = None
    else:
        if harm_type not in VALID_TYPES:
            harm_type = None
        if target not in VALID_TARGETS:
            target = None
    description = obj.get("description")
    if not isinstance(description, str):
        description = ""
    return {
        "label": label,
        "type": harm_type,
        "target": target,
        "description": description.strip(),
    }


def get_generated_obj(messages, model, processor, max_new_tokens=160):
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[prompt_text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    input_device = model.get_input_embeddings().weight.device
    inputs = {
        key: value.to(input_device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
        )
    trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs["input_ids"], generated)
    ]
    output_text = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return parse_generated_json(output_text)


def get_predicted_sample(sample, generated_obj):
    result = deepcopy(sample)
    result["prediction"] = generated_obj
    return result


def safely_process_sample(
    sample,
    model,
    processor,
    img_dir,
    examples=None,
    max_new_tokens=160,
    max_retries=3,
    modality="multimodal",
):
    messages = get_template_messages(sample, img_dir, examples, modality)
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            prediction = get_generated_obj(messages, model, processor, max_new_tokens)
            return get_predicted_sample(sample, prediction)
        except Exception as exc:
            last_error = exc
            print(f"Attempt {attempt}/{max_retries} failed for {sample.get('image')}: {exc}")
    raise RuntimeError(
        f"Could not generate a valid prediction for {sample.get('image')} after {max_retries} attempts"
    ) from last_error
