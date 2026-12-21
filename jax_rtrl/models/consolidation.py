"""Weight consolidation for online continual learning.

This module implements online weight consolidation for continual learning scenarios
where task boundaries are not known explicitly. Based on:
- "Overcoming catastrophic forgetting in neural networks" by Kirkpatrick et al. (2017)
- "Continual Learning Through Synaptic Intelligence" by Zenke et al. (2017)

Example usage for online continual learning:
    # Initialize consolidation state
    state = init_weight_consolidation_state(decay=0.95, theta=initial_params)

    # Online learning loop (no explicit task boundaries):
    for step, batch in enumerate(data_stream):
        # Compute loss with consolidation regularization
        def loss_with_consolidation(params):
            task_loss = your_task_loss(params, batch)
            consolidation_loss = compute_weight_consolidation_loss(state, params)
            return task_loss + consolidation_loss

        # Get gradients and update parameters
        grads = jax.grad(loss_with_consolidation)(params)
        old_params = params
        params = optimizer.update(grads, params)
        param_update = jax.tree.map(lambda new, old: new - old, params, old_params)

        # Update omega (importance weights) using gradients and parameter changes
        state = update_omega(state, grads, param_update)

        # Update regularization strength periodically or when distribution shifts
        if step % update_interval == 0:
            state = update_reg_strength(state, params, reset=False)
"""

from functools import partial
import operator
from typing import Literal
import jax
import jax.numpy as jnp
from flax.struct import dataclass
from jax_rtrl.util.checkpointing import checkpoint_tree_metadata, restore_params
from jax_rtrl.util.jax_util import zeros_like_tree
from jaxtyping import PyTree


@dataclass
class WeightConsolidationState:
    """Configuration for online weight consolidation."""

    omega: PyTree  # Importance weights (approximates Fisher Information)
    reg_strength: jax.Array  # Regularization strength per parameter
    theta_ref: jax.Array  # Reference parameters from last consolidation


@dataclass
class WeightConsolidationConfig:
    """Configuration for online weight consolidation."""

    cons_type: Literal["ewc", "si", None] = None  # Type of consolidation
    # apply_when: Literal["step", "episode"] = (
    #     "step"  # When to apply consolidation updates
    # )
    # apply_as: Literal["loss", "grad_scale"] = (
    #     "loss"  # How to apply consolidation (as loss or to scale gradients)
    # )
    decay: float = 0.95  # Decay factor for importance weights


class WeightConsolidation(object):
    """Online weight consolidation for continual learning."""

    def __init__(self, config: WeightConsolidationConfig):
        self.config = config

    def init(self, theta: jax.Array) -> WeightConsolidationState:
        if self.config.cons_type is None:
            return None
        return init_weight_consolidation_state(theta)

    def step(
        self, state, dL_dtheta=None, dtheta_dt=None, fisher=None
    ) -> WeightConsolidationState:
        """
        Accumulate importance in ``omega``; `episode` turns it into strengths.

        Parameters
        ----------
        state : WeightConsolidationState
            Current consolidation state.
        dL_dtheta, dtheta_dt : PyTree, optional
            Gradient of the objective and the applied update, used by SI.
        fisher : PyTree, optional
            Diagonal Fisher estimate, required by EWC: the mean over samples of the
            squared gradient of the policy's log-probability, not the squared mean.

        Returns
        -------
        WeightConsolidationState
            State with updated ``omega``.
        """
        if self.config.cons_type == "ewc":
            if fisher is None:
                raise ValueError("EWC needs `fisher`, the mean of squared per-sample gradients.")
            return state.replace(omega=jax.tree.map(jnp.add, state.omega, fisher))
        elif self.config.cons_type == "si":
            return update_omega(state, dL_dtheta, dtheta_dt)
        elif self.config.cons_type is not None:
            raise ValueError(f"Unknown consolidation type: {self.config.cons_type}")

    def episode(
        self, state, new_theta: jax.Array, num_steps: int = 1
    ) -> WeightConsolidationState:
        """
        Consolidate: decay the strengths once, add the importance, move the reference.

        Parameters
        ----------
        state : WeightConsolidationState
            Current consolidation state.
        new_theta : PyTree
            New reference parameters.
        num_steps : int
            Calls of `step` since the last consolidation. EWC averages over them.

        Returns
        -------
        WeightConsolidationState
            State with new strengths and reference, and ``omega`` reset.
        """
        if self.config.cons_type == "si":
            return update_reg_strength(
                state, new_theta, self.config.decay, reset_omega=True
            )
        elif self.config.cons_type == "ewc":
            return consolidate_fisher(state, new_theta, self.config.decay, num_steps)
        else:
            return self.set_theta_ref(state, new_theta)

    def set_theta_ref(self, state: WeightConsolidationState, new_theta_ref: jax.Array):
        """Set the reference parameters (theta_ref) for online weight consolidation.

        Args:
            state: The current consolidation state.
            new_theta_ref: The new reference parameters.
        """
        return state.replace(theta_ref=new_theta_ref)

    def loss(self, theta, state: WeightConsolidationState):
        if self.config.cons_type is None:
            print("WARNING: No consolidation type set, skipping consolidation loss.")
            return 0.0
        return compute_weight_consolidation_loss(theta, state)


def compute_weight_consolidation_loss(theta, state: WeightConsolidationState):
    """Compute the weight consolidation loss for online continual learning.

    The consolidation loss is: L_consolidation = λ * Σ reg_strength_i * (θ_i - θ*_i)²
    """

    def _consolidation_loss(strength, t, t_ref):
        return jnp.mean(strength * (t - t_ref) ** 2)

    return jax.tree.reduce(
        operator.add,
        jax.tree.map(
            _consolidation_loss,
            state.reg_strength,
            theta,
            state.theta_ref,
        ),
    )


def init_weight_consolidation_state(theta):
    """Initialize the state for online weight consolidation.

    Args:
        theta: Initial parameters.
    """
    return WeightConsolidationState(
        omega=zeros_like_tree(theta),
        reg_strength=zeros_like_tree(theta),
        theta_ref=theta,
    )


def restore_with_cons_state(path: str, params_target):
    """
    Restore params and, if it was saved alongside, the consolidation state.

    The checkpoint layout is read from its metadata, so this works for both
    `params` and `(params, cons_state)` checkpoints regardless of the hparams.

    Parameters
    ----------
    path : str
        Checkpoint directory (containing `ckpt/`).
    params_target : PyTree
        Params with the same structure as the saved ones.

    Returns
    -------
    params : PyTree
        Restored params.
    cons_state : WeightConsolidationState or None
        Restored consolidation state, None if the checkpoint has none.
    """
    meta = checkpoint_tree_metadata(path)
    has_cons_state = (
        isinstance(meta, (list, tuple))
        and len(meta) == 2
        and isinstance(meta[1], dict)
        and set(meta[1]) == {"omega", "reg_strength", "theta_ref"}
    )
    if not has_cons_state:
        return restore_params(path, tree=params_target), None
    target = (params_target, init_weight_consolidation_state(params_target))
    return restore_params(path, tree=target)


@partial(jax.jit, static_argnames=("reset_omega",))
def update_reg_strength(
    state: WeightConsolidationState,
    new_theta,
    decay: float = 1.0,
    reset_omega: bool = True,
    xi: float = 1e-6,
):
    """Update the regularization strength for synaptic intelligence.

    Args:
        state: The current consolidation state.
        new_theta: The new parameter value.
        decay: The decay factor for the exponential moving average.
        reset_omega: Whether to reset omega (useful for periodic consolidation).
        xi: A small positive value to prevent division by zero.

    Note:
        For online learning, this should be called periodically rather than
        after every update to avoid computational overhead.
    """

    def _update_reg_strength(reg_st, omega, t, t_ref):
        # Online update: balance between accumulated importance (omega) and parameter drift
        param_drift = (t - t_ref) ** 2 + xi
        importance_contribution = omega / param_drift
        return decay * reg_st + importance_contribution

    new_reg_strength = jax.tree.map(
        _update_reg_strength,
        state.reg_strength,
        state.omega,
        new_theta,
        state.theta_ref,
    )
    return state.replace(
        omega=zeros_like_tree(new_theta) if reset_omega else state.omega,
        reg_strength=new_reg_strength,
        theta_ref=new_theta,
    )


@jax.jit
def update_omega(state: WeightConsolidationState, dL_dtheta, dtheta_dt):
    """Update the importance weights (omega) for online continual learning with synaptic intelligence (Zenke, 2017).

    Args:
        state: The current consolidation state.
        dL_dtheta: The gradient of the loss with respect to the parameter.
        dtheta_dt: The update that was applied to the parameter.
    """

    # Synaptic Intelligence approximation
    return state.replace(
        omega=jax.tree.map(lambda o, g, d: o + g * d, state.omega, dL_dtheta, dtheta_dt)
    )


def fisher_diagonal(log_prob, params, samples, chunk_size: int = 64):
    """
    Estimate the diagonal Fisher information as the mean squared per-sample gradient.

    Parameters
    ----------
    log_prob : Callable
        Maps params and one sample to a scalar log-probability.
    params : PyTree
        Params to evaluate the Fisher information at.
    samples : PyTree
        Samples stacked along the first axis of every leaf.
    chunk_size : int
        Samples to differentiate in parallel; a remainder is dropped.

    Returns
    -------
    PyTree
        Fisher estimate, structured like ``params``.
    """
    n = jax.tree.leaves(samples)[0].shape[0]
    chunk_size = min(chunk_size, n)
    n_chunks = n // chunk_size
    chunks = jax.tree.map(
        lambda x: x[: n_chunks * chunk_size].reshape(n_chunks, chunk_size, *x.shape[1:]),
        samples,
    )

    def _add_chunk(total, chunk):
        grads = jax.vmap(jax.grad(log_prob), in_axes=(None, 0))(params, chunk)
        return jax.tree.map(lambda t, g: t + (g**2).sum(axis=0), total, grads), None

    total, _ = jax.lax.scan(_add_chunk, zeros_like_tree(params), chunks)
    return jax.tree.map(lambda t: t / (n_chunks * chunk_size), total)


@jax.jit
def consolidate_fisher(
    state: WeightConsolidationState, new_theta, decay: float, num_steps: int = 1
):
    """
    Consolidate for online EWC (Schwarz et al., 2018).

    Parameters
    ----------
    state : WeightConsolidationState
        State with the Fisher estimates of the last steps summed up in ``omega``.
    new_theta : PyTree
        New reference parameters.
    decay : float
        Factor on the old strengths.
    num_steps : int
        Number of estimates in ``omega``.

    Returns
    -------
    WeightConsolidationState
        State with ``reg_strength = decay * reg_strength + omega / num_steps``.
    """
    return state.replace(
        omega=zeros_like_tree(state.omega),
        reg_strength=jax.tree.map(
            lambda f, o: decay * f + o / num_steps, state.reg_strength, state.omega
        ),
        theta_ref=new_theta,
    )


def should_consolidate(
    state: WeightConsolidationState,
    current_theta,
    threshold: float = 0.01,
    min_steps: int = 100,
) -> bool:
    """Determine if consolidation should occur based on parameter drift.

    Args:
        state: Current consolidation state.
        current_theta: Current parameters.
        threshold: Relative change threshold for triggering consolidation.
        min_steps: Minimum steps before allowing consolidation.

    Returns:
        Boolean indicating whether consolidation should occur.
    """
    # Need minimum history before consolidating
    if hasattr(state, "step_count") and state.step_count < min_steps:
        return False

    # Compute relative parameter change magnitude
    def _relative_change(theta, theta_ref):
        diff_norm = jnp.linalg.norm(theta - theta_ref)
        ref_norm = jnp.linalg.norm(theta_ref)
        return diff_norm / (ref_norm + 1e-8)

    changes = jax.tree.map(_relative_change, current_theta, state.theta_ref)
    avg_change = jnp.mean(jnp.array(jax.tree.leaves(changes)))

    return avg_change > threshold
