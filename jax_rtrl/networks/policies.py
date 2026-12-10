from dataclasses import dataclass, field, replace
from chex import PRNGKey
from jax import numpy as jnp
import os

from flax import linen as nn
import jax

import jax_rtrl
from jax_rtrl.networks.autoencoders import (
    Autoencoder,
    AutoencoderConfig,
    ConvEncoder,
    ConvConfig,
)
from jax_rtrl.models.consolidation import restore_with_cons_state
from jax_rtrl.models.feedforward import MLPEnsemble
from jax_rtrl.models.seq_models import RNNEnsemble, RNNEnsembleConfig

import jax_rtrl.util
import jax_rtrl.util.checkpointing
from jax_rtrl.util.checkpointing import restore_remote
from jax_rtrl.util.jax_util import pprint_params


@dataclass(unsafe_hash=True, frozen=True)
class PolicyConfig(RNNEnsembleConfig):
    """RNNEnsembleConfig for Policies."""

    agent_type: str | None = None  # HACK: overwrites model_name in RNNEnsembleConfig

    # TODO: remove the mlp specific fields and use PolicyRNN only?
    # skip_connection: bool = False
    # norm: str | None = "layer"  # e.g. "layer", "batch", "group", None

    # CNN specific
    use_cnn: bool = False
    latent_size: int = 32
    cnn_config: ConvConfig = field(default_factory=ConvConfig)

    def __post_init__(self):
        super().__post_init__()
        if self.agent_type is not None:
            object.__setattr__(self, "model_name", self.agent_type)


class Policy(nn.Module):
    """Generic Policy Base Class."""

    a_dim: int
    config: PolicyConfig = field(default_factory=PolicyConfig)
    use_rnn: bool = False
    deterministic: bool = (
        False  # If True, use the mode of the distribution instead of sampling
    )

    def __call__(self, x):
        """Compute action or action distribution for given observation."""
        raise NotImplementedError()

    def call_and_sample(self, rng: PRNGKey, *args, **kwargs):
        """Compute action or action distribution for given observation."""
        out = self(*args, **kwargs)
        if self.use_rnn:
            *rest, out = out
        if isinstance(out, tuple):
            out = out[0]
        if self.deterministic:
            action = out.mode()
        else:
            action = out.sample(seed=rng)
        if self.use_rnn:
            return *rest, action
        else:
            return action


class PolicyMLP(Policy):
    """MLP Policy."""

    use_rnn: bool = False  # Do not alter!

    @nn.compact
    def __call__(self, x, training: bool = False):
        """Compute Action from observation."""
        if self.config.use_cnn:
            x = ConvEncoder(self.config.cnn_config, name="cnn")(x)
        layers = [self.config.hidden_size] * self.config.num_layers
        if self.config.output_layers:
            layers += list(self.config.output_layers)
        # layers += [self.a_dim]
        x = MLPEnsemble(
            out_size=self.a_dim,
            num_modules=self.config.num_modules,
            out_dist="Normal" if self.config.stochastic else "Deterministic",
            kwargs={"layers": layers, "norm": self.config.norm},
            name="mlp",
            skip_connection=self.config.skip_connection,
        )(x, training)
        return x


class PolicyRNN(nn.RNNCellBase, Policy):
    """RNN Policy."""

    use_rnn: bool = True  # Do not alter!
    loc_bounds: tuple[float, float] | None = None
    split_input: bool = False  # See RNNEnsemble

    def setup(self):
        """Initialize and set up the RNN configuration."""
        self.rnn = RNNEnsemble(
            self.config,
            out_size=self.a_dim,
            split_input=self.split_input,
            loc_bounds=self.loc_bounds,
            name="rnn",
        )

    @nn.compact
    def __call__(
        self,
        carry: jax.Array | None = None,
        x: jax.Array = None,
        training: bool = False,
        img: jax.Array = None,
        *args,
        **kwargs,
    ):  # type: ignore
        """Compute Action from observation.

        Argument order matches RNNEnsemble.__call__ so that both can be scanned by the same helpers.
        """
        if self.config.use_cnn:
            if img is None:
                img = x
                x = None
            img_enc = ConvEncoder(
                self.config.latent_size,
                self.config.cnn_config,
                name="cnn",
            )(img)
            if x is None:
                input_shape = img_enc.shape[:-1] + (0,)
                x = img_enc
            else:
                input_shape = x.shape
                x = jnp.concatenate([x, img_enc], axis=-1)
        else:
            input_shape = x.shape

        # Step RNN
        carry = carry or self.rnn.initialize_carry(jax.random.key(0), input_shape)
        carry, x = self.rnn(carry, x, training, *args, **kwargs)
        return carry, x

    @property
    def num_feature_axes(self) -> int:
        """Returns the number of feature axes of the RNN cell."""
        return 1

    def initialize_carry(self, rng: PRNGKey, input_shape: tuple[int, ...]):
        """Initialize the RNN cell carry."""
        if self.config.use_cnn:
            input_shape = input_shape[:-1] + (
                self.config.latent_size + input_shape[-1],
            )
        return self.rnn.initialize_carry(rng, input_shape)


class PolicyRTRL(PolicyRNN):
    """Ensemble RNN Policy."""

    def loss_and_grad_asnyc(self, loss_fn, carry, hidden, x, target):
        """Compute loss and gradients asynchronously.

        Parameters
        ----------
        params : dict
            Parameters for the RNN.
        loss_fn : callable
            Loss function to compute the loss.
        carry : Any
            Carry state for the RNN.
        hidden : Any
            Hidden state for the RNN.
        x : Any
            Input batch.
        target : Any
            Target batch.

        Returns
        -------
        tuple: A tuple containing:
        - loss (Any): Computed loss.
        - gradients (dict): Dictionary containing gradients for the RNN parameters and zeroed gradients for other parameters.
        """
        loss, rnn_grads = self.rnn.loss_and_grad_async(
            loss_fn, carry, hidden, x, target
        )
        return loss, {
            "params": {"rnn": rnn_grads["params"]},
            **{
                k: jax.tree.map(lambda x: jnp.zeros_like(x), v)
                for k, v in self.variables.items()
                if k != "params"
            },
        }


def _from_legacy_dict(config_dict: dict) -> "PolicyConfig":
    # HACK: support legacy config before layers was renamed to _layers
    if "layers" in config_dict:
        config_dict["_layers"] = config_dict.pop("layers")
    return PolicyConfig.from_dict(config_dict)


def _critic_is_bare_ensemble(ckpt_path: str) -> bool:
    """Check whether the saved critic is a bare `RNNEnsemble` instead of a `PolicyRNN`.

    Parameters
    ----------
    ckpt_path : str
        Path to the checkpoint directory.

    Returns
    -------
    bool
        True if the critic's params have no `rnn` level, False otherwise or if unknown.
    """
    meta = jax_rtrl.util.checkpointing.checkpoint_tree_metadata(ckpt_path)
    if (
        isinstance(meta, (list, tuple))
        and len(meta) == 2
        and isinstance(meta[1], dict)
        and set(meta[1]) == {"omega", "reg_strength", "theta_ref"}
    ):
        meta = meta[0]  # (params, cons_state)
    if not isinstance(meta, (list, tuple)) or not meta:
        return False
    critic_params = meta[-1].get("params", {}) if isinstance(meta[-1], dict) else {}
    return bool(critic_params) and "rnn" not in critic_params


def restore_policy_from_ckpt(
    ckpt_path: str, a_dim: int, return_cons_state: bool = False, **inputs
):
    """
    Restore a policy (and its autoencoder/critic, if trained) from a checkpoint.

    Parameters
    ----------
    ckpt_path : str
        Path to the checkpoint directory.
    a_dim : int
        Dimension of the action space.
    return_cons_state : bool
        Also return the weight consolidation state (None if not saved).
    **inputs : dict
        Inputs required to initialize the policy module (`x` and/or `img`).

    Returns
    -------
    models : PolicyRNN or tuple
        Bound modules in training order: `policy`, plus `autoencoder` if
        `use_autoencoder` and `critic` if `train_critic`. A bare `policy`
        if it's the only one.
    cons_state : WeightConsolidationState or None
        Only returned if `return_cons_state`.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint path {ckpt_path} does not exist.")
    config_dict = jax_rtrl.util.checkpointing.restore_config(ckpt_path)
    policy_config = _from_legacy_dict(config_dict.get("policy_config", config_dict))

    models, params = [], []
    autoencoder = None
    with_autoencoder = config_dict.get("use_autoencoder", False)
    if with_autoencoder:
        autoencoder_config = AutoencoderConfig.from_dict(
            config_dict.get("autoencoder_cfg")
        )
        policy_config = replace(
            policy_config, latent_size=autoencoder_config.latent_size
        )
        autoencoder = Autoencoder(
            inputs["img"].shape, config=autoencoder_config, name="autoencoder"
        )
        autoencoder_params = autoencoder.lazy_init(jax.random.PRNGKey(0), inputs["img"])
        inputs["x"] = jnp.zeros(autoencoder_config.latent_size)

    policy = PolicyRNN(a_dim=a_dim, config=policy_config)
    models.append(policy)
    params.append(policy.lazy_init(jax.random.PRNGKey(0), **inputs))

    if autoencoder is not None:
        models.append(autoencoder)
        params.append(autoencoder_params)

    if config_dict.get("train_critic", False):
        critic_config = _from_legacy_dict(config_dict.get("critic_config", {}))
        if _critic_is_bare_ensemble(ckpt_path):
            # RTR-IIL pretraining saves the critic as a bare RNNEnsemble (no "rnn" level)
            critic = RNNEnsemble(critic_config, out_size=1, name="critic")
        else:
            critic = PolicyRNN(a_dim=1, config=critic_config)
        # The critic sees the policy input plus the action taken
        init_x = inputs.get("x")
        if config_dict.get("train_critic") == "Q":
            init_a = jnp.zeros((a_dim,))
            init_x = (
                jnp.concatenate([init_x, init_a], axis=-1) if init_x is not None else init_a
            )
        models.append(critic)
        params.append(
            critic.lazy_init(
                jax.random.PRNGKey(0), None, x=init_x, img=inputs.get("img")
            )
        )

    target = tuple(params) if len(params) > 1 else params[0]
    variables, cons_state = restore_with_cons_state(ckpt_path, target)
    if len(models) == 1:
        models = models[0].bind(variables)
    else:
        models = tuple(m.bind(v) for m, v in zip(models, variables))

    if return_cons_state:
        return models, cons_state
    return models


def download_policy(ckpt_path: str, a_dim: int, **inputs):
    """Download a policy checkpoint from remote storage."""
    ckpt_path = restore_remote(ckpt_path)

    models = restore_policy_from_ckpt(
        a_dim=a_dim,
        ckpt_path=ckpt_path,
        **inputs,
    )
    print("Successfully restored policy from checkpoint:", ckpt_path)
    pprint_params(jax.tree.map(lambda m: m.variables, models))

    return models
