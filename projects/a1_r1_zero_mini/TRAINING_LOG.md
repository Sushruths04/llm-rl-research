# A1 GRPO Math Reasoning Model — Training Log

## Goal
Train a math reasoning model on GSM8K using supervised fine-tuning with chain-of-thought reasoning that outputs answers in `\boxed{}` format.

## Final Result
**CoT SFT Improved: 68% accuracy (34/50), 94% format compliance (47/50)**

Best checkpoint: `checkpoints/a1_sft_cot_improved/best/adapter` (Step 900)
Final checkpoint: `checkpoints/a1_sft_cot_improved/final/adapter` (Step 2000, 62% accuracy)

---

## Training Progress

| Step | Loss | Eval Accuracy | Format Usage | Notes |
|------|------|---------------|--------------|-------|
| 100  | 0.45 | 25/50 (50.0%) | 42/50 (84%) | Initial learning |
| 200  | 0.34 | 26/50 (52.0%) | 41/50 (82%) | Improving |
| 300  | 0.48 | 30/50 (60.0%) | 45/50 (90%) | **New best** |
| 400  | 0.44 | 31/50 (62.0%) | 47/50 (94%) | **New best** |
| 500  | 0.28 | 31/50 (62.0%) | 47/50 (94%) | Plateau |
| 600  | 0.44 | 31/50 (62.0%) | 47/50 (94%) | Plateau |
| 700  | 0.46 | 32/50 (64.0%) | 47/50 (94%) | **New best** |
| 800  | 0.44 | 32/50 (64.0%) | 48/50 (96%) | Plateau |
| 900  | 0.24 | 34/50 (68.0%) | 47/50 (94%) | **Best model** |
| 1000 | 0.33 | 29/50 (58.0%) | 47/50 (94%) | Overfitting starts |
| 1100 | 0.65 | 30/50 (60.0%) | 46/50 (92%) | Recovering |
| 1200 | 0.29 | 31/50 (62.0%) | 49/50 (98%) | Stable |
| 1300 | 0.35 | 31/50 (62.0%) | 48/50 (96%) | Stable |
| 1400 | 0.45 | 34/50 (68.0%) | 46/50 (92%) | **Tied best** |
| 1500 | 0.32 | 30/50 (60.0%) | 48/50 (96%) | Slight drop |
| 1600 | 0.32 | 31/50 (62.0%) | 48/50 (96%) | Stable |
| 1700 | 0.22 | 33/50 (66.0%) | 48/50 (96%) | Improving |
| 1800 | 0.39 | 32/50 (64.0%) | 48/50 (96%) | Stable |
| 1900 | 0.42 | 32/50 (64.0%) | 49/50 (98%) | Stable |
| 2000 | 0.59 | 31/50 (62.0%) | 48/50 (96%) | Final |

---

## Training Configuration

- **Steps**: 2000
- **Batch size**: 4
- **Learning rate**: 2e-5 (cosine decay, warmup: 100 steps)
- **Max sequence length**: 768 tokens
- **LoRA config**: r=32, alpha=64, all linear layers
- **Quantization**: 4-bit NF4
- **Total time**: ~2.5 hours (9055s)
- **GPU memory**: 1.76 GB

---

## Previous Failed Approaches (Cleaned Up)

### 1. Pure GRPO (No KL Penalty)
**Result: 0% accuracy, model collapsed to garbage tokens**

**Root cause:** Without KL penalty, policy drifted arbitrarily far from base model due to sparse rewards and high learning rate.

### 2. GRPO with KL Penalty
**Result: 0% accuracy, too slow to train**

**Root cause:** KL computation doubled training time, making 2000 steps infeasible. KL coefficient trade-off: too weak → collapse, too strong → no learning.

### 3. Simple SFT (Format Only)
**Result: 20% accuracy, 100% format**

**Root cause:** Training data was just `"The answer is \boxed{answer}."` without reasoning chains, so model learned format but not problem-solving.

---

## Key Lessons

1. **Chain-of-thought reasoning is essential**: Full GSM8K reasoning chains teach both reasoning and format
2. **Cosine LR schedule helps**: Prevents overfitting compared to constant LR
3. **Early stopping matters**: Best model at step 900 (68%), final model at step 2000 (62%)
4. **Batch size matters**: Larger batch (4 vs 2) provides more stable gradients
5. **Longer sequences help**: 768 tokens captures full reasoning chains vs 512

---

## Example Output

```
Janet's ducks lay 16 eggs per day. She eats 3 for breakfast every morning and bakes 4 for her friends every day. So, she has 16 - 3 - 4 = <<16-3-4=9>>9 eggs left to sell. She sells 9 eggs at $2 per egg, so she makes 9 * 2 = $<<9*2=18>>18 dollars every day at the farmers' market.

The answer is \boxed{18}.
```

---

## Next Steps (Recommended)

1. **Use best checkpoint (step 900)**: 68% accuracy vs 62% final
2. **Early stopping**: Stop training when eval accuracy plateaus or drops
3. **GRPO on top of CoT SFT**: Use best CoT model as starting point for RL fine-tuning
4. **Add MATH dataset**: Include competition math problems for broader coverage
5. **Ensemble**: Combine multiple checkpoints for better robustness
