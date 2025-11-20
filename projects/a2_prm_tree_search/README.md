# A2 PRM Tree Search Project README

## Process Reward Model + Tree Search

Train a PRM on Math-Shepherd dataset and use it to guide beam search for improved math reasoning.

### Quick Start

```bash
# Train PRM
python projects/a2-prm-tree-search/scripts/train_prm.py --config configs/prm_train.yaml

# Evaluate
python projects/a2-prm-tree-search/scripts/eval.py --model_path checkpoints/a2/prm_final
```

### Architecture

See [[A2 PRM Tree Search]] for full documentation.

### Dependencies

- [[Track 0 Shared Infrastructure]]
- [[A1 R1-Zero-Mini]] — Reuses Qwen Math base + reward utilities
