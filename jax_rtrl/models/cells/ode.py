from dataclasses import field
from typing import Literal
from chex import PRNGKey
import flax.linen as nn
import jax
import jax.numpy as jnp

from jax_rtrl.models.wirings import make_mask_initializer
from jax_rtrl.util.jax_util import tree_stack


class ODECell(nn.RNNCellBase):
    """Simple CTRNN cell."""

    num_units: int
    dt: float = 1.0
    T: float = 1.0
    solver: Literal["euler", "odeint"] = "euler"
    solver_steps: int = 1
    wiring: str | None = None
    wiring_kwargs: dict = field(default_factory=dict)

    def _f(self, h, x):
        """Compute the derivative of the state."""
        raise NotImplementedError("_f must be implemented in subclasses.")

    def _make_params(self, x):
        """Create parameters for ODECell."""
        # Define params
        w_shape = (self.num_units, x.shape[-1] + self.num_units + 1)
        if self.wiring is not None:
            self.variable(
                "wiring",
                "mask",
                make_mask_initializer(self.wiring, **self.wiring_kwargs),
                self.make_rng() if self.has_rng("params") else None,
                w_shape,
                int,
            )  # .value

    # @partial(jax.jit, static_argnames=("self", "T", "return_sequences"))
    def solve(self, h, x, T=None, return_sequences=False):
        """Solve ODE over time T with step dt."""
        if T is None:
            T = self.T
            dt = self.dt
        else:
            dt = T / self.solver_steps
        outs = []
        if self.solver == "euler":
            # Euler integration steps with dt
            for _ in range(0, self.solver_steps):
                h_dot = self._f(h, x)
                h = jax.tree.map(lambda a, b: a + b * dt, h, h_dot)
                if return_sequences:
                    outs.append(h)
        elif self.solver == "odeint":
            # Use jax.experimental.ode.odeint to solve the ODE
            from jax.experimental.ode import odeint

            def ode_func(h, t, x):
                return self._f(h, x)

            # odeint over a zero-length interval gives NaNs in the forward pass
            # and in its adjoint, and a jnp.where on the output alone does not
            # stop the NaN gradient. Integrate over a dummy positive horizon
            # where T <= 0 and keep h unchanged there.
            valid = T > 0
            T_safe = jnp.where(valid, T, 1.0)
            h_next = odeint(
                ode_func, h, jnp.array([0.0, T_safe]), x, hmax=self.dt / self.solver_steps
            )[-1]
            h = jax.tree.map(lambda a, b: jnp.where(valid, b, a), h, h_next)
        else:
            raise ValueError(f"Unknown solver: {self.solver}")

        if return_sequences:
            return tree_stack(outs)
        return h

    @nn.compact
    def __call__(self, h, x, T=None, return_sequences=False):  # noqa
        """Call ODE solver.

        Parameters
        ----------
        h : jnp.ndarray
            The hidden state of the RNN cell.
        x : jnp.ndarray
            The input to the RNN cell.
        T : float, optional
            The total time to integrate over. If None, uses self.T.
        return_sequences : bool, optional
            Whether to return the full sequence of hidden states or just the final state.
        """
        # Initialize hidden state
        if h is None:
            h = self.initialize_carry(self.make_rng(), x.shape)
        # Initialize parameters
        self._make_params(x)
        # Solve ODE
        out = self.solve(h, x, T, return_sequences)
        return out, out

    @property
    def num_feature_axes(self) -> int:
        """Returns the number of feature axes of the RNN cell."""
        return 1


class OnlineODECell(ODECell):
    """Online CTRNN module."""

    plasticity: str = "rtrl"
    non_rtrl_params: list[str] = field(default_factory=list)

    @nn.compact
    def __call__(self, carry, x, T=None, return_sequences=False):  # noqa
        """Call ODE solver."""
        # Initialize hidden state
        if carry is None:
            carry = self.initialize_carry(self.make_rng(), x.shape)
        # Initialize parameters
        self._make_params(x)
        # Solve ODE
        return self.solve(carry, x, T, return_sequences)

    def solve(
        self, carry, x, T=None, return_sequences=False, force_trace_compute=False
    ):
        """Solve ODE over time T with step dt."""
        if self.plasticity == "bptt":
            out = super().solve(carry, x, T, return_sequences)
            return out, out

        if T is None:
            dt = self.dt
        else:
            dt = T / self.solver_steps

        outs = []
        if self.solver == "euler":

            @jax.custom_vjp
            def f(_p, _carry, _x):
                h = _carry[0]
                h_dot = self.apply(_p, h, _x, method=self._f)
                h_next = jax.tree.map(lambda a, b: a + b * dt, h, h_dot)
                if force_trace_compute:
                    traces = self._trace_update(_carry, _p, _x)
                else:
                    traces = _carry[1:]
                return (h_next, *traces), h_next

            def fwd(_p, _carry, _x):
                """Forward pass with tmp for backward pass."""
                h = _carry[0]
                out = jax.tree.map(
                    lambda a, b: a + b * dt,
                    h,
                    self.apply(_p, h, _x, method=self._f),
                )
                # during init, traces are None -> avoid computing them
                if all([(_c is None) for _c in _carry[1:]]):
                    print("Skipping trace computation during init")
                    traces = _carry[1:]
                else:
                    traces = self._trace_update(_carry, _p, _x)
                # Primal output (same as f): ((h_next, *traces), h_next)
                primal_out = ((out, *traces), out)
                # Residuals: include params for bwd to access wiring structure
                residuals = (out, *traces, _p)
                return primal_out, residuals

            def bwd(residuals, y_bar):
                """Backward pass using RTRL."""
                # residuals = (out, *traces, _p)
                _p = residuals[-1]
                tmp = residuals[:-1]
                # carry, jp, jx, hebb = tmp
                df_dy = y_bar[-1]
                df_dy += y_bar[-2][0]  # Also include carry grad
                h, jp, jx = tmp
                # Split into RTRL and non-RTRL params (e.g. for infomax)
                _rtrl_grads = {
                    k: v for k, v in jp.items() if k not in self.non_rtrl_params
                }
                # Compute RTRL gradients
                grads_p, grads_x = self.online_gradient(
                    _rtrl_grads, jx, df_dy, plasticity=self.plasticity
                )
                # Merge with non-RTRL params
                grads_p.update(
                    {k: v for k, v in jp.items() if k in self.non_rtrl_params}
                )
                # grads_p['W'] += hebb
                carry = jax.tree.map(jnp.zeros_like, tmp)
                # Return gradients matching input structure: {'params': ..., 'wiring': ...}, carry, x
                # Create zero gradients for wiring (including mask) only if wiring exists
                if "wiring" in _p:
                    grads_wiring = {"mask": jnp.zeros_like(_p["wiring"]["mask"])}
                    return ({"params": grads_p, "wiring": grads_wiring}, carry, grads_x)
                else:
                    return ({"params": grads_p}, carry, grads_x)

            # Euler integration steps with dt
            f.defvjp(fwd, bwd)
            for _ in jnp.arange(0, self.solver_steps):
                carry, h = f(self.variables, carry, x)
                if return_sequences:
                    outs.append((carry, h))
        else:
            raise ValueError(
                f"Plasticity {self.plasticity} not supported for solver {self.solver}."
            )

        if return_sequences:
            return tree_stack(outs)
        return carry, h

    def _trace_update(self, carry, _p, x):
        raise NotImplementedError("_trace_update must be implemented in subclasses.")

    @staticmethod
    def online_gradient(jp, jx, df_dy, plasticity="rflo"):
        """Compute RTRL gradient."""
        if plasticity in ["rtrl", "snap0"]:
            def contract_trace(trace):
                param_shape = trace.shape[df_dy.ndim :]
                trace = trace.reshape(trace.shape[: df_dy.ndim] + (-1,))
                grad = jnp.einsum("...h,...hp->...p", df_dy, trace)
                return grad.reshape(grad.shape[:-1] + param_shape)

            grads_p = jax.tree.map(contract_trace, jp)
        else:
            grads_p = jax.tree.map(lambda t: (df_dy.T * t.T).T, jp)
        if len(df_dy.shape) > 1:
            # has batch dim
            grads_p = jax.tree.map(lambda x: jnp.mean(x, axis=0), grads_p)
        grads_x = jnp.einsum("...h,...hi->...i", df_dy, jx)
        return grads_p, grads_x

    def initialize_carry(self, rng: PRNGKey, input_shape: tuple[int, ...]):
        """Initialize the carry with jacobian traces."""
        h = super().initialize_carry(rng, input_shape)
        if self.plasticity == "bptt":
            return h

        # jh = jnp.zeros(h.shape[:-1] + (h.shape[-1], h.shape[-1]))
        jx = jnp.zeros(input_shape[:-1] + (h.shape[-1], input_shape[-1]))

        # initialize to get the parameter shapes
        _h = h
        leading_shape = input_shape[:-1]
        for _ in leading_shape:
            # Reduce to single example for init
            _h = _h[0]

        params = self.lazy_init(rng, (_h, None, None), jnp.zeros(input_shape[-1:]))

        if self.plasticity == "rtrl":
            leading_shape = h.shape

        # Initialize the jacobian traces
        jp = jax.tree.map(
            lambda x: jnp.zeros(leading_shape + x.shape), params["params"]
        )
        return h, jp, jx


def snap0(cell, carry, params, x, ode):
    """Compute jacobian trace update for RTRL."""
    h, jp, jx = carry
    # immediate jacobian (only this step)
    df_dw, df_dx = jax.jacrev(ode, argnums=[0, 2])(params, h, x)
    return jax.tree.map(lambda p: p * cell.dt, (df_dw, df_dx))


def rtrl(cell, carry, params, x, ode):
    """Compute jacobian trace update for RTRL."""
    h, jp, jx = carry

    # immediate jacobian (this step)
    df_dw, df_dh, df_dx = jax.jacrev(ode, argnums=[0, 1, 2])(params, h, x)

    # Propagate the previous trace through the ODE contribution; the identity
    # path is added separately, matching the Euler update h + dt * f(h, x).
    comm = jax.tree.map(lambda p: jnp.einsum("ij,j...->i...", df_dh, p), jp)
    comm_x = jnp.matmul(df_dh, jx)

    def rtrl_step(rec, rec_ode, dh):
        return rec + (rec_ode + dh) * cell.dt

    # Update dh_dw approximation
    dh_dw = jax.tree.map(rtrl_step, jp, comm, df_dw)

    # Update dh_dx approximation
    dh_dx = jax.tree.map(rtrl_step, jx, comm_x, df_dx)
    return dh_dw, dh_dx
