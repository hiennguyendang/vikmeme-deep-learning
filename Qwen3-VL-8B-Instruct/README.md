# Qwen3-VL baseline for ViHarMe

This folder contains the current Python inference/evaluation baseline using `Qwen/Qwen3-VL-8B-Instruct`, pinned to Hugging Face revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. It replaces Qwen2.5-VL in the active Python pipeline while keeping the same ViHarMe data format, Vietnamese classification prompt, prediction schema, resumable inference, and shared metric definitions.

The baseline is prompt-only: no model fine-tuning is performed. By default it is zero-shot (`shots_per_class=0`). If few-shot prompting is explicitly enabled, examples are sampled only from `train.json`.

## Setup

Use a recent PyTorch build compatible with the server's CUDA driver, then install:

```bash
pip install -r Qwen3-VL-8B-Instruct/requirements.txt
```

The model card recommends Transformers 4.57.0 or a newer source release. If the installed Transformers package does not expose `Qwen3VLForConditionalGeneration`, upgrade it. FlashAttention 2 is optional; the loader uses PyTorch SDPA if it is unavailable or fails to initialize.

On the first online run, Hugging Face downloads the model and processor into its cache. The four model weight shards currently total about 16.3 GiB on disk; runtime also needs additional GPU memory for the vision inputs, activations, and generation cache. No weight files are stored in this repository. For an offline server, transfer a complete local Hugging Face model directory and pass it using `--model-name /path/to/Qwen3-VL-8B-Instruct --local-files-only`.

## Run

From the repository root:

```bash
python Qwen3-VL-8B-Instruct/infer.py \
  --data-dir ./sample-data \
  --image-dir ./sample-data/images \
  --output ./Qwen3-VL-8B-Instruct/output/run/predictions.json \
  --shots-per-class 0

python Qwen3-VL-8B-Instruct/eval.py \
  --predictions ./Qwen3-VL-8B-Instruct/output/run/predictions.json \
  --output ./Qwen3-VL-8B-Instruct/output/run/performance.json
```

For a local model directory, also pass `--model-name <directory> --local-files-only`. Use a fresh `--output` path when changing model, prompt, revision, or shot count; resume metadata prevents silently combining incompatible runs.

The runner is multimodal: every example includes both the meme image and its OCR text field in one request. There are no image-only or text-only inference modes. Qwen3-VL can also perform visual OCR itself, but this baseline retains the dataset OCR as an explicit prompt input so the task setup remains comparable to the previous runner.

## Historical Qwen2.5 files

The sibling `Qwen2.5-VL-7B-Instruct/` directory is retained only for the old Qwen2.5 notebooks and their output artifacts. Those notebooks and results were not migrated or updated; do not use them as the current Qwen3-VL entry point or attribute their reported scores to Qwen3-VL.
