"""Tests for weight consolidation."""

import jax.numpy as jnp
import numpy as np

from jax_rtrl.models.consolidation import (
    WeightConsolidation,
    WeightConsolidationConfig,
    fisher_diagonal,
)


def test_ewc_decays_once_per_consolidation():
    """Regression: EWC decayed on every step, so old strengths vanished within an update."""
    cons = WeightConsolidation(WeightConsolidationConfig(cons_type="ewc", decay=0.5))
    state = cons.init(jnp.zeros(1)).replace(reg_strength=jnp.array([8.0]))
    for fisher in (1.0, 2.0, 3.0):
        state = cons.step(state, fisher=jnp.array([fisher]))
    state = cons.episode(state, jnp.ones(1), num_steps=3)
    np.testing.assert_allclose(state.reg_strength, [0.5 * 8.0 + 2.0])
    np.testing.assert_allclose(state.omega, [0.0])
    np.testing.assert_allclose(state.theta_ref, [1.0])


def test_fisher_diagonal_matches_gaussian():
    """Regression: EWC squared the batch-mean gradient, which is near zero here."""
    rng = np.random.default_rng(0)
    w, sigma = 1.5, 0.5
    x = rng.normal(size=4096).astype(np.float32)
    y = w * x + sigma * rng.normal(size=4096).astype(np.float32)

    def log_prob(params, sample):
        x, y = sample
        return -0.5 * ((y - params * x) / sigma) ** 2

    fisher = fisher_diagonal(log_prob, jnp.array(w), (x, y))
    np.testing.assert_allclose(fisher, (x**2).mean() / sigma**2, rtol=0.1)
