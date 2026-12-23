"""
projects/a1-r1-zero-mini/src/kl_controller.py — Adaptive KL controller.

Implements the InstructGPT-style adaptive KL controller that adjusts
the KL penalty coefficient β based on observed KL divergence.

If KL > target, increase β (penalize more).
If KL < target, decrease β (allow more exploration).

Usage:
    from projects.a1_r1_zero_mini.src.kl_controller import AdaptiveKLController

    kl_ctrl = AdaptiveKLController(
        init_beta=0.01,
        target_kl=0.05,
        horizon=100,
    )

    for step in range(2000):
        kl = compute_kl(...)
        beta = kl_ctrl.update(kl)
        loss = policy_loss + beta * kl
"""


class AdaptiveKLController:
    """
    Adaptive KL penalty controller (InstructGPT style).

    Adjusts β proportionally to how far the observed KL is from the target.

    Args:
        init_beta: Initial KL penalty coefficient.
        target_kl: Target KL divergence (nats).
        horizon: Number of steps over which to adjust β.
    """

    def __init__(
        self,
        init_beta: float = 0.01,
        target_kl: float = 0.05,
        horizon: int = 100,
    ):
        self.beta = init_beta
        self.target_kl = target_kl
        self.horizon = horizon

    def update(self, current_kl: float) -> float:
        """
        Update β based on observed KL divergence.

        β_new = β_old * exp((KL_current - KL_target) / horizon)

        Args:
            current_kl: Observed KL divergence this step.

        Returns:
            Updated β value.
        """
        # Proportional adjustment
        error = current_kl - self.target_kl
        self.beta *= (1 + error / self.horizon)

        # Clamp to reasonable range
        self.beta = max(1e-4, min(self.beta, 10.0))

        return self.beta

    @property
    def value(self) -> float:
        """Current β value."""
        return self.beta
