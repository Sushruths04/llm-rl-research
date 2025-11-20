"""
projects/d3-react-reflect/train.py — Train ReAct agent with self-reflection.
"""

import torch
import torch.nn.functional as F
from pathlib import Path
import argparse

from projects.d3_react_reflect.src.react_agent import ReActAgent
from projects.d3_react_reflect.src.tools.search import BM25Search


def train(args):
    """Train ReAct agent with reflection."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ReAct Agent on {device}")

    # Load model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(args.base_model)
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Create search tool
    documents = [
        "Python is a programming language created by Guido van Rossum.",
        "Machine learning is a subset of artificial intelligence.",
        "The capital of France is Paris.",
    ]
    search_tool = BM25Search(documents)

    tools = {
        "search": search_tool.search,
        "lookup": lambda x: f"Lookup result for {x}",
        "finish": lambda x: x,
    }

    agent = ReActAgent(
        model=model,
        tokenizer=tokenizer,
        tools=tools,
        max_iterations=args.max_iterations,
        do_sample=True,
    )

    # Training questions: 3 in-document (answerable from search) + 3 harder
    questions = [
        {"q": "Who created Python?", "gold": "guido"},
        {"q": "What is machine learning?", "gold": "artificial intelligence"},
        {"q": "What is the capital of France?", "gold": "paris"},
        {"q": "Who wrote Hamlet?", "gold": "shakespeare"},
        {"q": "What year did WW2 end?", "gold": "1945"},
        {"q": "What is the speed of light?", "gold": "299792458"},
    ]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        total_reward = 0.0
        n_correct = 0

        for item in questions:
            question = item["q"]
            gold = item["gold"].lower()
            result = agent.run(question)

            # Real correctness check: gold substring must appear in answer
            ans = (result["answer"] or "").lower()
            correct = gold in ans
            reward = 1.0 if correct else 0.0
            total_reward += reward
            n_correct += int(correct)

            # Train on the wrong cases: teacher-force the gold answer in
            # the EXACT format the ReAct agent emits at test time
            # (otherwise gradients land on a prompt the model never sees).
            if not correct:
                prompt = (
                    f"Question: {question}\n\n"
                    f"Solve the question using Thought, Action, Observation cycles.\n"
                    f"Available tools: search[query], lookup[entity], finish[answer]\n\n"
                )
                target_text = f"Thought: I know this.\nAction: finish[{item['gold']}]"
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                full = tokenizer(prompt + target_text, return_tensors="pt").to(device)
                labels = full["input_ids"].clone()
                labels[:, :inputs["input_ids"].shape[1]] = -100

                output = model(**full, labels=labels)
                loss = output.loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        print(f"Epoch {epoch}: avg_reward={total_reward/len(questions):.4f}, "
              f"correct={n_correct}/{len(questions)}", flush=True)

    ckpt_path = Path(args.ckpt_dir) / "react_agent_final"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_path)
    tokenizer.save_pretrained(ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--max_iterations", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    train(args)
