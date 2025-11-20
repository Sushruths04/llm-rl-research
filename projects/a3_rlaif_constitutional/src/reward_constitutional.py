"""
projects/a3-rlaif-constitutional/src/reward_constitutional.py — Constitutional reward.

Reward = judge_score(final_answer) - length_penalty * total_length

Usage:
    from projects.a3_rlaif_constitutional.src.reward_constitutional import compute_reward

    reward = compute_reward(trajectory, judge, constitution, length_penalty=0.001)
"""

from projects.a3_rlaif_constitutional.src.judge import JudgeLLM


def compute_reward(
    trajectory: list[tuple[str, str]],
    judge: JudgeLLM,
    prompt: str,
    constitution: str,
    length_penalty: float = 0.001,
) -> float:
    """
    Compute constitutional reward for a multi-turn trajectory.

    Reward = judge_score(final_answer) - length_penalty * total_length

    Args:
        trajectory: List of (role, text) from multi_turn_rollout.
        judge: JudgeLLM instance.
        prompt: Original question.
        constitution: Constitution text.
        length_penalty: Penalty per token (anti-verbosity).

    Returns:
        Reward value in [0, 1].
    """
    # Get final answer (last turn)
    final_answer = trajectory[-1][1]

    # Judge score
    score = judge.score(prompt, final_answer, constitution)

    # Length penalty
    total_length = sum(len(text.split()) for _, text in trajectory)
    penalty = length_penalty * total_length

    return max(0.0, score - penalty)
