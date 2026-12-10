"""Tests for the per-run checkpoint directories and artifact names."""

import os

from jax_rtrl.util import checkpointing as ckpt


class _Logger(dict):
    def __init__(self, run_id):
        super().__init__()
        self.run_id = run_id


def test_default_path_is_per_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = ckpt.run_ckpt_path("models", "brax-ant", _Logger("aaa"))
    b = ckpt.run_ckpt_path("models", "brax-ant", _Logger("bbb"))
    assert a == os.path.join("artifacts", "models", "brax-ant", "aaa")
    assert a != b


def test_explicit_path_wins():
    assert ckpt.run_ckpt_path("models", "ant", _Logger("x"), ckpt_path="some/dir") == "some/dir"


def test_dummy_logger_gets_stable_local_id():
    first = ckpt.run_id(_Logger("dummy"))
    assert first.startswith("local-")
    assert ckpt.run_id(None) == first


def test_env_name_is_sanitized():
    path = ckpt.run_ckpt_path("pretrain", "user/dataset:v1", _Logger("r"))
    assert path == os.path.join("artifacts", "pretrain", "user-dataset-v1", "r")


def test_temporary_dir_is_unique_and_removable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = ckpt.run_ckpt_path("models", "ant", _Logger("r"), temporary=True)
    b = ckpt.run_ckpt_path("models", "ant", _Logger("r"), temporary=True)
    assert a != b and os.path.isdir(a)
    assert os.path.dirname(a) == os.path.abspath(os.path.join("artifacts", "models", "ant"))
    assert ckpt.remove_temporary_ckpt(a) and not os.path.exists(a)


def test_remove_leaves_non_temporary_dirs(tmp_path):
    keep = tmp_path / "artifacts" / "models" / "ant" / "run1"
    keep.mkdir(parents=True)
    assert not ckpt.remove_temporary_ckpt(str(keep))
    assert keep.exists()


def test_model_artifact_name():
    assert ckpt.model_artifact_name("models", "brax-ant", _Logger("r1")) == "brax-ant_best_r1"
    assert ckpt.model_artifact_name("pretrain", "ds", _Logger("r1"), "last") == "pretrain-ds_last_r1"
