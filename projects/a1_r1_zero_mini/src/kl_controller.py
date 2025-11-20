"""Adaptive KL penalty controller (InstructGPT style)."""


class AdaptiveKLController:
    """Adjusts β proportionally to how far observed KL is from target."""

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
        """Update β based on observed KL divergence: β *= (1 + err/horizon)."""
        error = current_kl - self.target_kl
        self.beta *= (1 + error / self.horizon)

        # Clamp to reasonable range
        self.beta = max(1e-4, min(self.beta, 10.0))

        return self.beta

    @property
    def value(self) -> float:
        """Current β value."""
        return self.beta
