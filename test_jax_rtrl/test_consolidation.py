"""Tests for weight consolidation."""

import jax.numpy as jnp
import numpy as np

from jax_rtrl.models.consolidation import WeightConsolidation, WeightConsolidationConfig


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
