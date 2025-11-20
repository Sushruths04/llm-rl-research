"""CPU smoke test for PRMModel using distilgpt2 and dummy (prompt, label) pairs."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from projects.a2_prm_tree_search.src.prm_model import PRMModel


def main():
    torch.manual_seed(42)
    device = torch.device("cpu")
    base_id = "distilgpt2"

    print(f"[smoke] base={base_id}, device={device}")
    tokenizer = AutoTokenizer.from_pretrained(base_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModel.from_pretrained(base_id)
    hidden_dim = base.config.hidden_size  # distilgpt2 = 768

    class _Wrapped(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, output_hidden_states=True, **kw):
            out = self.m(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            return type("O", (), {"hidden_states": out.hidden_states})()

    model = PRMModel(_Wrapped(base), hidden_dim=hidden_dim).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[smoke] params trainable/total = {trainable:,}/{total:,}")

    prompts = [
        "Q: 2+2? Step 1: 2+2=4. Step 2: done.",
        "Q: 3+5? Step 1: 3+5=8. Step 2: done.",
        "Q: 7-2? Step 1: 7-2=5.",
        "Q: 10/2? Step 1: 10/2=5.",
        "Q: 2+2? Step 1: 2+2=5. Step 2: done.",  # wrong
        "Q: 3+5? Step 1: 3+5=9.",  # wrong
        "Q: 7-2? Step 1: 7-2=6.",  # wrong
        "Q: 10/2? Step 1: 10/2=4.",  # wrong
    ]
    labels = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.float32, device=device)

    enc = tokenizer(prompts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    losses = []
    print("[smoke] training 20 steps with BCE")
    for step in range(20):
        scores = model(input_ids, attention_mask)
        loss = F.binary_cross_entropy(scores, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 5 == 0:
            print(f"  step {step}: loss={loss.item():.4f}")
    print(f"  step 19: loss={losses[-1]:.4f}")

    ckpt_dir = Path("/home/laptop/AUtonomous/rl-advanced/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "prm_final.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "base_id": base_id,
        "hidden_dim": hidden_dim,
        "loss_start": losses[0],
        "loss_end": losses[-1],
    }, ckpt_path)
    print(f"[smoke] saved real checkpoint to {ckpt_path}")
    print(f"[smoke] loss {losses[0]:.4f} -> {losses[-1]:.4f}  (delta={losses[-1]-losses[0]:+.4f})")


if __name__ == "__main__":
    main()
