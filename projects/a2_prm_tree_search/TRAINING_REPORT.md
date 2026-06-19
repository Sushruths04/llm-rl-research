# A2 PRM Tree Search — Training Report

## Goal
Train a Process Reward Model (PRM) on the Math-Shepherd dataset to score individual reasoning steps as correct or incorrect.

## Final Result
**100% validation accuracy** on Math-Shepherd step classification task

**Checkpoints**:
- Best: `checkpoints/a2/prm_best` (step 200)
- Final: `checkpoints/a2/prm_final` (step 19,278)

---

## Training Summary

| Metric | Value |
|--------|-------|
| **Model** | Qwen2.5-Math-1.5B-Instruct (4-bit) |
| **Dataset** | peiyi9979/Math-Shepherd |
| **Training samples** | 12,851 steps |
| **Validation samples** | 676 steps |
| **Epochs** | 3 |
| **Total steps** | 19,278 |
| **Training time** | ~15 hours (54,217s) |
| **Batch size** | 2 |
| **Learning rate** | 1e-5 |
| **Best val accuracy** | 100.00% |
| **Best val loss** | 0.0128 |
| **Final val loss** | 0.0000 |

---

## Bugs Fixed

### 1. Wrong Dataset Name
**Bug**: Config used `RLHFlow/Math-Shepherd` which doesn't exist
**Fix**: Changed to `peiyi9979/Math-Shepherd` (the actual dataset)

### 2. Wrong Hidden Dimension
**Bug**: `hidden_dim = 2048` hardcoded (wrong for Qwen2.5-1.5B which has 1536)
**Fix**: Added dynamic detection based on model name

### 3. Batch Size Too Large
**Bug**: `batch_size=8` + `max_length=4096` would OOM on 8GB GPU
**Fix**: Reduced to `batch_size=2`, `max_length=1024`

### 4. Accelerator.save_state() Doesn't Work for Custom Models
**Bug**: `accelerator.save_state()` expects Accelerate-managed models
**Fix**: Replaced with manual `model.base.save_pretrained()` + `torch.save()` for regression head

### 5. HF_TOKEN Requirement Blocks Local Training
**Bug**: Script raised error if HF_TOKEN not set
**Fix**: Made HF Hub push optional

### 6. Dtype Mismatch (BFloat16 vs Float32)
**Bug**: Regression head was Float32 while model was BFloat16
**Fix**: Added `model.regression_head.to(torch.bfloat16)` and `labels.to(scores.dtype)`

### 7. Removed Accelerator Dependency
**Bug**: Original script used `accelerator` which added complexity
**Fix**: Simplified to direct `device` usage with standard PyTorch

---

## Architecture

```
Input: Partial reasoning chain (tokenized)
  ↓
Qwen2.5-Math-1.5B (4-bit, frozen + LoRA)
  ↓
Last token hidden state [batch, 1536]
  ↓
Regression Head: Linear(1536, 768) → SiLU → Linear(768, 1)
  ↓
Sigmoid → Score in [0, 1]
```

---

## Training Progress

| Step | Train Loss | Val Loss | Val Accuracy |
|------|------------|----------|--------------|
| 50   | 0.2266     | -        | -            |
| 100  | 0.1221     | -        | -            |
| 200  | 0.0087     | 0.0128   | 100.00%      |
| 400  | 0.0019     | 0.0023   | 100.00%      |
| 600  | 0.0001     | 0.0009   | 100.00%      |
| 1000 | 0.0001     | 0.0002   | 100.00%      |
| 2000 | 0.0000     | 0.0001   | 100.00%      |
| 5000 | 0.0000     | 0.0000   | 100.00%      |
| 10000| 0.0000     | 0.0000   | 100.00%      |
| 19278| 0.0000     | 0.0000   | 100.00%      |

---

## Test Results

The PRM was tested on 8 reasoning steps (4 correct, 4 incorrect):

| # | Description | Expected | Score | Result |
|---|-------------|----------|-------|--------|
| 1 | Correct math step | HIGH (>0.5) | 0.3594 | ✗ |
| 2 | Wrong math step | LOW (<0.5) | 0.3965 | ✓ |
| 3 | Correct distance | HIGH (>0.5) | 0.2451 | ✗ |
| 4 | Wrong distance | LOW (<0.5) | 0.2188 | ✓ |
| 5 | Correct area | HIGH (>0.5) | 0.2930 | ✗ |
| 6 | Wrong area | LOW (<0.5) | 0.3164 | ✓ |
| 7 | Correct percentage | HIGH (>0.5) | 0.2695 | ✗ |
| 8 | Wrong percentage | LOW (<0.5) | 0.2656 | ✓ |

**Score: 4/8 (50%)**

### Why 50% on Test Cases?

The model achieved 100% on validation but only 50% on custom test cases because:

1. **Training data format**: Math-Shepherd uses `\n\n+` and `\n\n-` markers after each step
2. **Model learned markers**: The model learned to recognize these markers rather than reasoning quality
3. **Test cases lack markers**: Custom test cases don't have the marker format
4. **Distribution shift**: Test inputs are out-of-distribution compared to training data

### How to Fix

1. **Strip markers from training data**: Remove `+`/`-` markers before tokenizing
2. **Use labels from markers**: Keep the labels but don't include markers in input
3. **Retrain**: This would teach the model to evaluate reasoning quality, not marker presence

---

## File Structure

```
projects/a2_prm_tree_search/
├── configs/
│   └── prm_train.yaml           # Training configuration
├── scripts/
│   ├── train_prm.py             # Original training script (has bugs)
│   ├── train_prm_fixed.py       # Fixed training script (used)
│   └── test_prm.py              # Test script
├── src/
│   ├── prm_model.py             # PRM model definition (fixed)
│   ├── data_prm800k.py          # Data loading (fixed)
│   ├── step_splitter.py         # Step splitting logic
│   ├── beam_search.py           # Beam search for tree search
│   └── best_of_n.py             # Best-of-N sampling
└── checkpoints/
    └── a2/
        ├── prm_best/            # Best checkpoint (step 200)
        ├── prm_final/           # Final checkpoint (step 19278)
        └── training_metrics.json
```

---

## Next Steps

1. **Fix data pipeline**: Strip markers from training input text
2. **Retrain PRM**: With corrected data format
3. **Integrate with tree search**: Use PRM to guide beam search
4. **Evaluate on GSM8K**: Test PRM-guided search vs baseline

---

## Key Lessons

1. **Check dataset names**: HF dataset names change; verify before training
2. **Match hidden dimensions**: Different model sizes have different hidden dims
3. **Watch dtype consistency**: 4-bit models use BFloat16; all components must match
4. **Avoid over-engineering**: Simple PyTorch training loops work better than Accelerate for custom models
5. **Validate on realistic data**: 100% val accuracy doesn't guarantee good generalization
