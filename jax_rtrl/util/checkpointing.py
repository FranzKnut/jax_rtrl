"""Checkpointing utilities using Orbax."""

import json
from dataclasses import asdict
import os
import shutil
import tempfile
import time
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


# Root of all local checkpoints written by training runs, see `run_ckpt_path`
ARTIFACTS_DIR = "artifacts"
# Prefix of the temporary checkpoint directories made by `run_ckpt_path`
TEMP_PREFIX = "tmp_"
_LOCAL_RUN_ID = None


def run_id(logger=None) -> str:
    """Return the run id of ``logger``, or one unique to this process if it has none.

    Parameters
    ----------
    logger : DummyLogger, optional
        Logger of the run. Loggers without a run (``run_id`` missing, empty or
        ``"dummy"``) get ``local-<time>-<pid>``, the same for the whole process.

    Returns
    -------
    str
        Id that names the run's checkpoint directory and model artifacts.
    """
    global _LOCAL_RUN_ID
    rid = getattr(logger, "run_id", None) if logger is not None else None
    if rid and rid != "dummy":
        return str(rid)
    if _LOCAL_RUN_ID is None:
        _LOCAL_RUN_ID = f"local-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    return _LOCAL_RUN_ID


def _clean_name(name: str | None) -> str:
    return str(name).replace("/", "-").replace(":", "-") if name else "default"


def run_ckpt_path(
    kind: str,
    env_name: str | None,
    logger=None,
    ckpt_path: str | None = None,
    temporary: bool = False,
) -> str:
    """Choose the checkpoint directory of a training run.

    All trainers use this, so that parallel sweep runs never share a directory:

    - ``ckpt_path`` given: used as is. ``wandb:`` artifacts are downloaded first,
      see `restore_remote`.
    - Otherwise ``artifacts/<kind>/<env_name>/<run_id>/``.
    - With ``temporary``, a fresh ``tmp_<run_id>_*`` directory in
      ``artifacts/<kind>/<env_name>/``, for runs that upload their model and delete
      the local copy afterwards with `remove_temporary_ckpt`.

    Parameters
    ----------
    kind : str
        What is saved, e.g. ``"models"`` (RL agents), ``"pretrain"``, ``"encoder"``.
    env_name : str or None
        Environment or dataset name, ``"default"`` if None.
    logger : DummyLogger, optional
        Logger of the run, its run id names the directory, see `run_id`.
    ckpt_path : str, optional
        Explicit local path or ``wandb:`` artifact, which overrides the default.
    temporary : bool, optional
        Make a temporary directory. Ignored if ``ckpt_path`` is given.

    Returns
    -------
    str
        The checkpoint directory.
    """
    if ckpt_path:
        return restore_remote(ckpt_path) if ckpt_path.startswith("wandb:") else ckpt_path
    base = os.path.join(ARTIFACTS_DIR, kind, _clean_name(env_name))
    if temporary:
        os.makedirs(base, exist_ok=True)
        return tempfile.mkdtemp(prefix=f"{TEMP_PREFIX}{run_id(logger)}_", dir=base)
    return os.path.join(base, run_id(logger))


def remove_temporary_ckpt(path: str) -> bool:
    """Delete a checkpoint directory made by `run_ckpt_path` with ``temporary=True``.

    Other directories are left alone, so this is safe to call on any checkpoint path.

    Parameters
    ----------
    path : str
        Checkpoint directory.

    Returns
    -------
    bool
        Whether the directory was deleted.
    """
    if not os.path.basename(os.path.normpath(path)).startswith(TEMP_PREFIX):
        return False
    shutil.rmtree(path, ignore_errors=True)
    return True


def model_artifact_name(kind: str, env_name: str | None, logger=None, tag: str = "best") -> str:
    """Name of a run's model artifact, unique per run.

    A fixed name like ``"best"`` would make every run a version of one collection, so
    that ``collection:latest`` could be another run's model.

    Parameters
    ----------
    kind : str
        As in `run_ckpt_path`. ``"models"`` is left out of the name, which keeps the
        names of RTRRL's earlier artifacts.
    env_name : str or None
        Environment or dataset name.
    logger : DummyLogger, optional
        Logger of the run, see `run_id`.
    tag : str, optional
        Which checkpoint, e.g. ``"best"`` or ``"last"``.

    Returns
    -------
    str
        ``<env>_<tag>_<run_id>``, prefixed with ``<kind>-`` unless kind is ``"models"``.
    """
    name = f"{_clean_name(env_name)}_{tag}_{run_id(logger)}"
    return name if kind == "models" else f"{kind}-{name}"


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
