"""Full PRM training on CPU: 200 steps, 24 labeled math steps, BCE loss."""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from projects.a2_prm_tree_search.src.prm_model import PRMModel


PROMPTS_CORRECT = [
    "Q: 2+2? Step 1: 2+2=4. Step 2: The answer is 4.",
    "Q: 3+5? Step 1: 3+5=8. Step 2: The answer is 8.",
    "Q: 7-2? Step 1: 7-2=5. Step 2: The answer is 5.",
    "Q: 10/2? Step 1: 10/2=5. Step 2: The answer is 5.",
    "Q: 6*3? Step 1: 6*3=18. Step 2: The answer is 18.",
    "Q: 15-7? Step 1: 15-7=8. Step 2: The answer is 8.",
    "Q: 4*4? Step 1: 4*4=16. Step 2: The answer is 16.",
    "Q: 20/4? Step 1: 20/4=5. Step 2: The answer is 5.",
    "Q: 9+6? Step 1: 9+6=15. Step 2: The answer is 15.",
    "Q: 12-5? Step 1: 12-5=7. Step 2: The answer is 7.",
    "Q: 3*7? Step 1: 3*7=21. Step 2: The answer is 21.",
    "Q: 18/6? Step 1: 18/6=3. Step 2: The answer is 3.",
]

PROMPTS_WRONG = [
    "Q: 2+2? Step 1: 2+2=5. Step 2: The answer is 5.",
    "Q: 3+5? Step 1: 3+5=9. Step 2: The answer is 9.",
    "Q: 7-2? Step 1: 7-2=6. Step 2: The answer is 6.",
    "Q: 10/2? Step 1: 10/2=4. Step 2: The answer is 4.",
    "Q: 6*3? Step 1: 6*3=15. Step 2: The answer is 15.",
    "Q: 15-7? Step 1: 15-7=9. Step 2: The answer is 9.",
    "Q: 4*4? Step 1: 4*4=12. Step 2: The answer is 12.",
    "Q: 20/4? Step 1: 20/4=6. Step 2: The answer is 6.",
    "Q: 9+6? Step 1: 9+6=14. Step 2: The answer is 14.",
    "Q: 12-5? Step 1: 12-5=8. Step 2: The answer is 8.",
    "Q: 3*7? Step 1: 3*7=18. Step 2: The answer is 18.",
    "Q: 18/6? Step 1: 18/6=4. Step 2: The answer is 4.",
]


def main():
    torch.manual_seed(42)
    device = torch.device("cpu")
    base_id = "distilgpt2"

    print(f"[A2 PRM full train] base={base_id}, device={device}")
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModel.from_pretrained(base_id)
    hidden_dim = base.config.hidden_size

    class _Wrapped(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, output_hidden_states=True, **kw):
            out = self.m(input_ids=input_ids, attention_mask=attention_mask,
                         output_hidden_states=True)
            return type("O", (), {"hidden_states": out.hidden_states})()

    model = PRMModel(_Wrapped(base), hidden_dim=hidden_dim).to(device)
    total = sum(p.numel() for p in model.parameters())
    print(f"[A2] total params: {total:,}")

    all_prompts = PROMPTS_CORRECT + PROMPTS_WRONG
    all_labels = ([1.0] * len(PROMPTS_CORRECT)) + ([0.0] * len(PROMPTS_WRONG))
    labels_full = torch.tensor(all_labels, dtype=torch.float32, device=device)

    enc = tokenizer(all_prompts, padding=True, truncation=True,
                    max_length=64, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)

    N_STEPS = 200
    BATCH = 8
    losses = []

    print(f"[A2] training {N_STEPS} steps, dataset={len(all_prompts)} examples, batch={BATCH}")
    for step in range(N_STEPS):
        idx = torch.randperm(len(all_prompts))[:BATCH]
        b_ids = input_ids[idx]
        b_mask = attention_mask[idx]
        b_labels = labels_full[idx]

        scores = model(b_ids, b_mask)
        loss = F.binary_cross_entropy(scores, b_labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())

        if step % 20 == 0 or step == N_STEPS - 1:
            with torch.no_grad():
                all_scores = model(input_ids, attention_mask)
                preds = (all_scores > 0.5).float()
                acc = (preds == labels_full).float().mean().item()
            print(f"  step {step:3d}: loss={loss.item():.4f}  full_acc={acc:.2f}", flush=True)

    with torch.no_grad():
        all_scores = model(input_ids, attention_mask)
        preds = (all_scores > 0.5).float()
        acc = (preds == labels_full).float().mean().item()
        correct_scores = all_scores[:len(PROMPTS_CORRECT)].mean().item()
        wrong_scores = all_scores[len(PROMPTS_CORRECT):].mean().item()

    print(f"\n[A2] Results:")
    print(f"  loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"  accuracy: {acc:.2f}  ({int(acc*len(all_prompts))}/{len(all_prompts)})")
    print(f"  avg score correct={correct_scores:.3f}, wrong={wrong_scores:.3f}")

    ckpt_dir = Path("/home/laptop/AUtonomous/rl-advanced/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "prm_final.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "base_id": base_id,
        "hidden_dim": hidden_dim,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "accuracy": acc,
    }, ckpt_path)
    print(f"[A2] checkpoint saved to {ckpt_path}")


if __name__ == "__main__":
    main()
