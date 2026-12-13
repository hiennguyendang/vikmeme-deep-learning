# ViHarMe paper reproduction package

This is a source-only package for the paper's baselines and ViKmeme. It contains code, configuration, dependency files, and run instructions. It does not contain ViHarMe data, pretrained or fine-tuned weights, generated predictions, or training-result files.

## What is included

| Method | Source folder | Paper configuration |
|---|---|---|
| Majority | `Majority/` | Fixed majority-class reference; no training checkpoint. |
| mBERT | `mBERT/` | Top four encoder layers and classifier fine-tuned. |
| PhoBERT | `PhoBERT/` | Top four encoder layers and classifier fine-tuned. |
| ResNet-152 | `ResNet/` | `layer4` and classifier fine-tuned. |
| MemeCLIP | `MemeCLIP/` | CLIP encoders frozen; projection, adapters, and classification head trained. |
| Qwen3-VL-8B | `Qwen3-VL-8B-Instruct/` | Multimodal zero-shot and one-example-per-class prompting over image plus OCR; no fine-tuning. |
| ViKmeme | `ViKmeme/` | Frozen feature encoders with a trained context-fusion head; trained through Modal. |

“Partial fine-tuning” describes the supervised transformer and ResNet baselines. Majority and Qwen3-VL are not fine-tuned; ViKmeme also freezes its pretrained feature encoders.

## Data required

Obtain the dataset separately and place it at `sample-data/` in this package:

```text
sample-data/
├── train.json
├── dev.json
├── test.json
├── memeclip.csv
└── images/
    └── ...
```

The JSON split files must use the ViHarMe schema expected by the scripts, and `memeclip.csv` must contain the fields expected by the MemeCLIP loader. The package intentionally has no dataset or image files.

## Environment

Use Python 3.10 or 3.11. Create an environment and install a PyTorch build that matches the machine's CUDA driver, then install the core dependencies:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements-lock-cu124.txt` records the baseline execution environment with CUDA 12.4. Use it on a compatible Linux/CUDA 12.4 machine when you need the closest dependency match; it may not install cleanly on other CUDA versions or operating systems.

For Qwen3-VL, install the model-specific requirements as well:

```bash
python -m pip install -r Qwen3-VL-8B-Instruct/requirements.txt
```

The Qwen3-VL weights are not included. The first online run downloads the pinned Hugging Face checkpoint (`Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`), about 16.3 GiB on disk. The mBERT, PhoBERT, ResNet, CLIP/MemeCLIP, BLIP-2, and ViSoBERT pretrained backbones are also external dependencies and are downloaded or mounted by their respective runners.

## Run the baselines

Run commands from this folder after placing the data under `sample-data/`.

```bash
python Majority/main.py --data-dir ./sample-data
python mBERT/main.py --data-dir ./sample-data --output-dir ./outputs/mBERT
python PhoBERT/main.py --data-dir ./sample-data --output-dir ./outputs/PhoBERT
python ResNet/main.py --data-dir ./sample-data --output-dir ./outputs/ResNet --finetune-strategy layer4
```

MemeCLIP reads `sample-data/memeclip.csv` and `sample-data/images/`. Its output location can be set with `VIHARME_MEMECLIP_OUTPUT_DIR` before running:

```bash
VIHARME_MEMECLIP_OUTPUT_DIR=./outputs/MemeCLIP python MemeCLIP/code/main.py
```

For PowerShell, set the variable with `$env:VIHARME_MEMECLIP_OUTPUT_DIR='./outputs/MemeCLIP'` on the line before the Python command.

## Run Qwen3-VL

The paper's zero-shot setting uses no training examples. The few-shot setting uses one training example for each class, sampled with seed 42.

```bash
python Qwen3-VL-8B-Instruct/infer.py \
  --data-dir ./sample-data \
  --output ./outputs/Qwen3-VL/zero_shot/predictions.json \
  --shots-per-class 0
python Qwen3-VL-8B-Instruct/eval.py \
  --predictions ./outputs/Qwen3-VL/zero_shot/predictions.json \
  --output ./outputs/Qwen3-VL/zero_shot/performance.json

python Qwen3-VL-8B-Instruct/infer.py \
  --data-dir ./sample-data \
  --output ./outputs/Qwen3-VL/one_shot/predictions.json \
  --shots-per-class 1 --seed 42
python Qwen3-VL-8B-Instruct/eval.py \
  --predictions ./outputs/Qwen3-VL/one_shot/predictions.json \
  --output ./outputs/Qwen3-VL/one_shot/performance.json
```

The recorded one-shot run selected `e317eb9b909d45e0b2542fc884f0b2eb.jpg` and `fc5d6c508c0d4884bdac56b45081b6a5.jpg` from the training split. The baseline prompt is defined in `Qwen3-VL-8B-Instruct/prompts.py`; ViKmeme's label-blind context prompts are in `ViKmeme/vikmeme/prompts.py`.

## Run ViKmeme

ViKmeme uses Modal for Qwen3-VL context generation, retrieval, pretrained feature extraction, and training. It requires a Modal account and a Serper API key for web retrieval. Follow `ViKmeme/README.md` to upload the data and configure the secret and Modal volume.

The paper's main method uses projected concatenation (`E8_concat`) and reports a knowledge-dropout probability of 0.1. The source default for `p_know_drop` is 0.0, so pass the paper setting at training time. First prepare the knowledge and frozen features, then train and report the selected run:

```bash
cd ViKmeme
modal run modal_app.py --stage kb,entities,retrieve,notes,features --run full
modal run modal_app.py --stage train --run full --only E8_concat --params "p_know_drop=0.1" --name paper_main
modal run modal_app.py --stage evaluate,report --run full --only E8_concat --name paper_main
```

The pipeline expects data to have been uploaded to the Modal volume. A fresh end-to-end run can regenerate metrics, but external retrieval responses, model-library versions, and hardware can change its outputs.

## Checkpoints

Trained checkpoints are maintained separately and are not tracked in this source repository. The checkpoint bundle's manifest identifies each run and the matching experiment. The baseline training scripts save their selected checkpoints in the output directories described by their configurations. Majority and Qwen3-VL have no fine-tuned weights because they are a rule-based and a prompt-only baseline, respectively.

## Paper score reference

These are the reported single-run test scores. They are included only as a reference for the paper; exact regeneration is not guaranteed by this package.

| Method | Harmful-class F1 | Weighted F1 |
|---|---:|---:|
| Majority | 0.00% | 60.20% |
| mBERT | 44.94% | 52.80% |
| PhoBERT | 53.97% | 71.87% |
| ResNet-152 | 24.24% | 51.92% |
| MemeCLIP | 52.17% | 68.47% |
| Qwen3-VL zero-shot | 55.88% | 71.28% |
| Qwen3-VL few-shot (one example per class) | 65.57% | 79.48% |
| ViKmeme-BLIP2 | 66.67% | 81.10% |
