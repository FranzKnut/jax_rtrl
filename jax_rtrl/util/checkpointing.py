"""Checkpointing utilities using Orbax."""

import json
from dataclasses import asdict
import os
from typing import Callable
import jax
import numpy as np
from jaxtyping import PyTree
from orbax import checkpoint
from simple_parsing import Serializable


def get_wandb_artifact(artifact_path: str):
    """Get wandb artifact by id."""
    import wandb

    if artifact_path.startswith("wandb:"):
        artifact_path = artifact_path.replace("wandb:", "")
    if wandb.run:
        print(f"Linked {artifact_path} to current wandb run.")
        artifact = wandb.run.use_artifact(artifact_path)
    else:
        api = wandb.Api()
        artifact = api.artifact(artifact_path)
    return artifact


def restore_remote(artifact_id: str, force_download=False) -> str:
    """Try to download wandb artifact if needed. Returns local path.

    Also checks if the path exists locally."""

    # Get from wandb
    path = artifact_id
    if artifact_id.startswith("wandb:"):
        path = artifact_id.replace("wandb:", "")
    ancestor = get_wandb_artifact(path)
    restore_path = os.path.join("artifacts/restored", path)
    if not os.path.exists(restore_path) or force_download:
        restore_path = ancestor.download(root=restore_path)
    if not os.path.exists(restore_path):
        raise FileNotFoundError(f"Checkpoint not found: {restore_path}")
    return restore_path


def restore_config(path: str) -> dict:
    """Restore config from checkpoint path."""
    path = os.path.abspath(path)
    hparams_file_path = os.path.join(path, "hparams.json")

    if os.path.exists(hparams_file_path):
        with open(hparams_file_path) as f:
            restored_hparams = json.load(f)
        if isinstance(restored_hparams, str):
            # Recover from twice-serialized json
            restored_hparams = json.loads(restored_hparams)
    else:
        restored_hparams = {}
    return restored_hparams


def restore_params(path: str, tree: PyTree = None) -> PyTree | None:
    """Restore parameters from orbax checkpoint.

    Parameters
    ----------
    path : str
        Path to the checkpoint directory.
    tree : PyTree, optional
        A PyTree structure that matches the parameters to be restored.
        See `orbax.checkpoint.PyTreeCheckpointer.restore` for details.

    Returns
    -------
    PyTree or None
        Restored parameters, or None if no checkpoint found.
    """
    path = os.path.abspath(path)
    orbax_path = os.path.join(path, "ckpt")

    try:
        if tree is None:
            checkpointer = checkpoint.Checkpointer(
                checkpoint.StandardCheckpointHandler()
            )
            restore_args = checkpoint.args.StandardRestore(
                item=None,
                strict=True,
                fallback_sharding=jax.sharding.SingleDeviceSharding(
                    jax.local_devices()[0]
                ),
            )
            params = checkpointer.restore(orbax_path, args=restore_args)
        else:
            checkpointer = checkpoint.StandardCheckpointer()
            params = checkpointer.restore(orbax_path, tree, strict=True)
    except FileNotFoundError:
        print(f"Checkpoint not found at {orbax_path}. Returning None.")
        params = None
    return params


def checkpoint_tree_metadata(path: str) -> PyTree | None:
    """Return the saved tree structure (array metadata as leaves), or None if missing."""
    orbax_path = os.path.join(os.path.abspath(path), "ckpt")
    if not os.path.exists(orbax_path):
        return None
    item_metadata = checkpoint.StandardCheckpointer().metadata(orbax_path).item_metadata
    return getattr(item_metadata, "tree", item_metadata)


def restore_params_and_config(
    path: str, tree: PyTree = None
) -> tuple[PyTree | None, dict]:
    """Restore params and config from checkpoint."""
    params = restore_params(path, tree)
    config = restore_config(path)
    return params, config


def config_diff(cfg1: dict, cfg2: dict) -> dict:
    """Return a dict of differences between two configs.

    Returns
    -------
    dict
        A flat dict where keys are the differing keys using dot notation for nested keys,
        Values are tuples of (cfg1_value, cfg2_value).
    """
    diff = {}
    for k in cfg1.keys() | cfg2.keys():
        v1 = cfg1.get(k, None)
        v2 = cfg2.get(k, None)
        if isinstance(v1, dict) and isinstance(v2, dict):
            nested_diff = config_diff(v1, v2)
            if nested_diff:
                for k2, v2 in nested_diff.items():
                    diff[f"{k}.{k2}"] = v2
        elif v1 != v2:
            diff[k] = (v1, v2)
    return diff


def save_config(path, hparams: dict | Serializable):
    """Save config to checkpoint."""
    path = os.path.abspath(path)
    hparams_file_path = os.path.join(path, "hparams.json")
    os.makedirs(path, exist_ok=True)
    if not isinstance(hparams, dict):
        # Try to convert to dict
        if hasattr(hparams, "to_dict"):
            hparams = hparams.to_dict()
        else:
            hparams = asdict(hparams)
    with open(hparams_file_path, "w") as f:
        json.dump(hparams, f, default=str)


NORMALIZATION_FILE = "normalization.npz"


def save_normalization(path: str, stats: dict[str, dict[str, np.ndarray]] | None):
    """Save input normalization statistics next to a checkpoint.

    Parameters
    ----------
    path : str
        Checkpoint directory.
    stats : dict or None
        ``{part: {field: array}}``, e.g. ``{"obs": {"mean": ..., "count": ...}}``. An empty or
        None value removes a stale file, so the checkpoint doesn't pick up another run's statistics.
    """
    file = os.path.join(os.path.abspath(path), NORMALIZATION_FILE)
    if not stats:
        if os.path.exists(file):
            os.remove(file)
        return
    os.makedirs(os.path.dirname(file), exist_ok=True)
    np.savez(file, **{f"{part}.{field}": np.asarray(v) for part, d in stats.items() for field, v in d.items()})


def restore_normalization(path: str) -> dict[str, dict[str, np.ndarray]] | None:
    """Load the statistics saved by `save_normalization`, or None if the checkpoint has none."""
    file = os.path.join(os.path.abspath(path), NORMALIZATION_FILE)
    if not os.path.exists(file):
        return None
    stats = {}
    with np.load(file) as data:
        for key in data.files:
            part, field = key.split(".", 1)
            stats.setdefault(part, {})[field] = data[key]
    return stats


def checkpointing(
    path: str, fresh=False, hparams: dict | Serializable = None, tree: PyTree = None
) -> tuple[tuple[PyTree | None, dict], Callable[[PyTree], str]]:
    """Set up checkpointing at given path.

    Parameters
    ----------
    path : str
        Path to the checkpoint directory.
    fresh : bool, optional
        If True, overwrite existing checkpoint. Default is False.
    hparams : dict, optional
        Hyper-parameters to be saved alongside model params.
    tree : PyTree, optional
        A PyTree structure that matches the parameters to be restored.
        See `orbax.checkpoint.PyTreeCheckpointer.restore` for details.

    Returns
    -------
    tuple[PyTree | None, dict]
        - Restored parameters, or None if no checkpoint found or fresh is True.
        - Restored or provided hyper-parameters.
    save_model : Callable[[PyTree], str]
        function (PyTree -> str) for saving given PyTree that returns the path to the checkpoint (for logging).
    """
    path = os.path.abspath(path)
    hparams_file_path = os.path.join(path, "hparams.json")

    checkpointer = checkpoint.StandardCheckpointer()
    orbax_path = os.path.join(path, "ckpt")

    def save_model(_params):
        _params = jax.tree.map(
            lambda x: jax.device_put(x, jax.devices("cpu")[0]), _params
        )
        checkpointer.save(orbax_path, _params, force=True)
        checkpointer.wait_until_finished()
        return path

    restored_params = None
    restored_hparams = {}
    print(path, end=": ")
    exists = os.path.exists(path)
    if not exists:
        print("No checkpoint found")
    else:
        if fresh:
            print("Overwriting existing local checkpoint")
        else:
            restored_params, restored_hparams = restore_params_and_config(path, tree)
            print("Restored checkpoint")
            if isinstance(hparams, Serializable):
                hparams = hparams.to_dict()
            diffs = config_diff(restored_hparams, hparams) if hparams else {}
            if diffs:
                print("Config differences between restored and current:")
                for k, (v1, v2) in diffs.items():
                    print(f"  {k}: restored={v1}, current={v2}")

    if (not exists or fresh) and hparams is not None:
        save_config(path, hparams)

    return (restored_params, restored_hparams), save_model
