"""
projects/c3-muzero/src/mcts.py — MCTS with PUCT selection.
"""

import math
import numpy as np


class MCTSNode:
    """MCTS node for MuZero planning."""

    def __init__(self, prior=0.0):
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children = {}

    @property
    def q_value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def select_child(self, c_puct=1.5):
        """Select child with highest PUCT score."""
        total_visits = sum(child.visit_count for child in self.children.values())

        best_score = -float('inf')
        best_child = None

        for action, child in self.children.items():
            score = child.q_value + c_puct * child.prior * \
                    math.sqrt(total_visits) / (1 + child.visit_count)
            if score > best_score:
                best_score = score
                best_child = child

        return best_child


def muzero_mcts(root_state, representation_fn, dynamics_fn, prediction_fn,
                num_simulations=50, c_puct=1.5, dirichlet_alpha=0.3,
                dirichlet_epsilon=0.25, n_actions=7):
    """
    Run MCTS in learned latent space.

    root_state: s_0 = h(observation)
    representation_fn: h(o) -> s_0
    dynamics_fn: g(s, a) -> (r, s_next)
    prediction_fn: f(s) -> (policy, value)
    """
    root = MCTSNode()

    # Initialize root with prediction
    policy, value = prediction_fn(root_state)
    policy_np = policy.detach().cpu().numpy().flatten()
    value_scalar = value.detach().cpu().item()
    policy_probs = softmax(policy_np)

    # Add Dirichlet noise at root
    noise = np.random.dirichlet([dirichlet_alpha] * n_actions)
    policy_probs = (1 - dirichlet_epsilon) * policy_probs + dirichlet_epsilon * noise

    for action in range(n_actions):
        root.children[action] = MCTSNode(prior=policy_probs[action])

    for _ in range(num_simulations):
        node = root
        state = root_state
        history = []

        # Selection
        while node.children:
            child = node.select_child(c_puct)
            action = [a for a, c in node.children.items() if c is child][0]
            reward, state = dynamics_fn(state, action)
            history.append((node, action, reward))
            node = child

        # Expansion
        policy, value = prediction_fn(state)
        policy_np = policy.detach().cpu().numpy().flatten()
        value_scalar = value.detach().cpu().item()
        policy_probs = softmax(policy_np)
        for action in range(n_actions):
            if action not in node.children:
                node.children[action] = MCTSNode(prior=policy_probs[action])

        # Backup
        backup_value = value_scalar
        for parent_node, action, reward in reversed(history):
            reward_scalar = reward.item() if hasattr(reward, 'item') else float(reward)
            backup_value = reward_scalar + 0.99 * backup_value  # Discount
            parent_node.children[action].visit_count += 1
            parent_node.children[action].value_sum += backup_value

    # Return action distribution from visit counts
    action_probs = np.zeros(n_actions)
    for action, child in root.children.items():
        action_probs[action] = child.visit_count
    action_probs /= action_probs.sum()

    return action_probs


def softmax(logits):
    probs = np.exp(logits - np.max(logits))
    return probs / probs.sum()
