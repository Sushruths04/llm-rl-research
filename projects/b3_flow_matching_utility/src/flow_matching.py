"""
projects/b3-pi-zero-flow/src/flow_matching.py — Conditional flow matching utilities.
"""

import torch


class ConditionalFlowMatcher:
    """
    Conditional Flow Matching with linear interpolation (Conditional OT).

    x_t = (1-t) * x_0 + t * x_1
    u_t = x_1 - x_0  (constant velocity)
    """

    def sample_location_and_conditional_flow(self, x_0, x_1):
        """
        Sample t, x_t, and target velocity.

        x_0: [batch, ...] — noise
        x_1: [batch, ...] — data

        Returns: t, x_t, target_velocity
        """
        t = torch.rand(x_0.shape[0], device=x_0.device)
        # Broadcast t to match shape
        t_expanded = t.view(-1, *([1] * (x_0.dim() - 1)))

        # Linear interpolation
        x_t = (1 - t_expanded) * x_0 + t_expanded * x_1

        # Target velocity (constant for linear interpolation)
        velocity = x_1 - x_0

        return t, x_t, velocity


def euler_ode_solve(vector_field, x_0, cond, n_steps=5):
    """
    Solve ODE dx/dt = v_θ(x, t, c) using Euler integration.

    vector_field: function(x, t, cond) → velocity
    x_0: [batch, ...] — initial noise
    cond: [batch, cond_dim] — condition
    n_steps: Number of Euler steps

    Returns: x_1 — final sample
    """
    x = x_0.clone()
    dt = 1.0 / n_steps

    for i in range(n_steps):
        t = torch.full((x.shape[0],), i * dt, device=x.device)
        velocity = vector_field(x, t, cond)

        # Clip velocity for stability
        velocity = torch.clamp(velocity, -10, 10)

        # Euler step
        x = x + dt * velocity

    return x
