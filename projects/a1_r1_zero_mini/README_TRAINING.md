# A1 Training Framework — Plug & Play Guide

## Quick Start

### 1. Edit the config file
```bash
nano configs/training_config.yaml
```

### 2. Run training
```bash
python3 scripts/train.py
```

That's it. The script reads everything from the config file.

---

## Configuration File

Edit `configs/training_config.yaml` to change:

```yaml
# Model settings
model:
  base_id: "Qwen/Qwen2.5-0.5B-Instruct"  # Change this for different models
  lora_r: 32
  lora_alpha: 64

# Training settings
training:
  steps: 2000
  batch_size: 4
  learning_rate: 2e-5
  warmup_steps: 100
  max_length: 768
  checkpoint_dir: "checkpoints/my_model"  # Where to save

# Data settings
data:
  dataset: "gsm8k"  # or "math", or custom
  format_instruction: "\n\nSolve the problem step by step. Put your final answer in \\boxed{}."

# Eval settings
eval:
  eval_every: 100
  eval_size: 50
  save_every: 200
```

---

## Changing the Base Model

Just change `model.base_id` in the config:

| Model | Config Value | VRAM Needed |
|-------|-------------|-------------|
| Qwen2.5-0.5B | `Qwen/Qwen2.5-0.5B-Instruct` | ~1.5 GB |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B-Instruct` | ~2.5 GB |
| Qwen2.5-3B | `Qwen/Qwen2.5-3B-Instruct` | ~4 GB |
| Llama-3.2-1B | `meta-llama/Llama-3.2-1B-Instruct` | ~2 GB |

---

## Changing the Dataset

### GSM8K (default)
```yaml
data:
  dataset: "gsm8k"
```

### MATH (competition math)
```yaml
data:
  dataset: "math"
```

### Custom dataset
Create a JSON file with your data:
```json
[
  {"question": "What is 2+2?", "answer": "4"},
  {"question": "What is 10*5?", "answer": "50"}
]
```

Then in config:
```yaml
data:
  dataset: "custom"
  custom_path: "data/my_data.json"
```

---

## Training from a Checkpoint (Resume)

To continue training from a saved checkpoint:
```yaml
training:
  resume_from: "checkpoints/my_model/best/adapter"
```

---

## Testing Your Model

After training, test with:
```bash
python3 scripts/test_model.py --checkpoint checkpoints/my_model/best/adapter
```

---

## File Structure

```
projects/a1_r1_zero_mini/
├── configs/
│   └── training_config.yaml    # <- Edit this
├── scripts/
│   ├── train.py                # <- Main training script
│   └── test_model.py           # <- Test your model
├── src/
│   ├── data.py                 # Data loading
│   └── reward.py               # Reward functions
└── checkpoints/
    └── my_model/               # <- Your trained models
        ├── best/
        ├── final/
        └── adapter_step_*/
```

---

## Common Workflows

### Train a math model on Qwen 1.5B
```yaml
model:
  base_id: "Qwen/Qwen2.5-1.5B-Instruct"
training:
  steps: 1000
  batch_size: 2
  checkpoint_dir: "checkpoints/math_1.5b"
```

### Train on custom data
```yaml
data:
  dataset: "custom"
  custom_path: "data/my_questions.json"
training:
  checkpoint_dir: "checkpoints/custom_model"
```

### Fine-tune an existing checkpoint
```yaml
training:
  resume_from: "checkpoints/math_1.5b/best/adapter"
  steps: 500
  checkpoint_dir: "checkpoints/math_1.5b_v2"
```
