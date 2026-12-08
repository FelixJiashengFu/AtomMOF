"""Round-2 hardening regressions: each test pins one audit finding."""
import argparse
import os
import pickle
from pathlib import Path

import pytest
import torch

# zeopp_utils refuses to import without ZEO_PATH; point it at a nonexistent
# binary so the missing-executable path is exercised for real.
os.environ.setdefault("ZEO_PATH", "/nonexistent/zeo++/network")

from src.data.sampler.dynamic import DynamicBatchSampler, _ddp_sync_device  # noqa: E402
from src.data.sampler.overfit import OverfitSampler  # noqa: E402
from src.evaluation._io import load_prediction_file  # noqa: E402
from src.evaluation.collate_predictions import main as collate_main  # noqa: E402
from src.utils import zeopp_utils  # noqa: E402
from src.utils.lmdb_utils import get_data, write_lmdb  # noqa: E402


class _Evil:
    """Pickle payload that would run a shell command on an unsafe load."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (os.system, (f"touch {self.marker}",))


def _make_dynamic_sampler(n, **kwargs):
    sampler = torch.utils.data.SequentialSampler(list(range(n)))
    return DynamicBatchSampler(
        dataset=list(range(n)),
        sampler=sampler,
        max_batch_units=kwargs.pop("max_batch_units", 10),
        sort_key=lambda i: 1,
        **kwargs,
    )


# ---------------------------------------------------------------- dynamic sampler


def test_dynamic_sampler_small_dataset_does_not_crash_on_bucket_size():
    # Regression: len(dataset) < num_buckets made bucket_size 0 and
    # range(..., step=0) raised ValueError.
    sampler = _make_dynamic_sampler(5, num_buckets=100)
    batches = list(sampler)
    assert sorted(i for batch in batches for i in batch) == list(range(5))
    assert all(len(batch) > 0 for batch in batches)


def test_dynamic_sampler_seed_is_reproducible_per_epoch():
    sampler = _make_dynamic_sampler(60, num_buckets=4, shuffle=True, seed=7, max_batch_units=1000)
    first = [list(batch) for batch in sampler]
    sampler.set_epoch(0)
    assert [list(batch) for batch in sampler] == first
    sampler.set_epoch(1)
    assert [list(batch) for batch in sampler] != first


def test_ddp_sync_device_follows_backend(monkeypatch):
    import src.data.sampler.dynamic as dynamic

    monkeypatch.setattr(dynamic.dist, "get_backend", lambda: "gloo")
    assert _ddp_sync_device() == torch.device("cpu")
    monkeypatch.setattr(dynamic.dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert _ddp_sync_device() == torch.device("cuda", 0)


# ---------------------------------------------------------------- overfit sampler


def test_overfit_sampler_rejects_empty_dataset():
    with pytest.raises(ValueError, match="non-empty"):
        OverfitSampler(num_samples=10, dataset_len=0)


def test_overfit_sampler_seed_is_reproducible():
    sampler = OverfitSampler(num_samples=20, dataset_len=8, seed=3)
    assert list(sampler) == list(sampler)
    assert len(sampler) == 20


# ---------------------------------------------------------------- safe prediction loading


def test_load_prediction_file_missing_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="Could not find prediction file"):
        load_prediction_file(tmp_path / "nope.pt")


def test_load_prediction_file_roundtrips_plain_prediction_types(tmp_path):
    payload = {"exception": False, "x": torch.ones(2), "n": 3, "items": [None, {"a": torch.zeros(1)}]}
    path = tmp_path / "pred.pt"
    torch.save(payload, path)
    loaded = load_prediction_file(path)
    assert loaded["exception"] is False and loaded["n"] == 3
    assert torch.equal(loaded["x"], torch.ones(2))
    assert loaded["items"][0] is None


def test_load_prediction_file_rejects_malicious_pickle_without_executing(tmp_path):
    marker = tmp_path / "pwned"
    path = tmp_path / "evil.pt"
    torch.save(_Evil(marker), path)
    with pytest.raises(Exception):  # weights_only unpickler must refuse os.system
        load_prediction_file(path)
    assert not marker.exists()


def test_collate_main_refuses_missing_raw_outputs_and_deletes_nothing(tmp_path):
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    args = argparse.Namespace(pred_dir=str(pred_dir), keep_raw_outputs=False)
    with pytest.raises(FileNotFoundError, match="raw outputs directory"):
        collate_main(args)
    assert pred_dir.is_dir()


def test_collate_main_refuses_empty_raw_outputs_dir(tmp_path):
    pred_dir = tmp_path / "pred"
    (pred_dir / "raw_outputs").mkdir(parents=True)
    args = argparse.Namespace(pred_dir=str(pred_dir), keep_raw_outputs=False)
    with pytest.raises(FileNotFoundError, match="No predictions_") :
        collate_main(args)
    # The old code saved an empty collation and then deleted raw_outputs.
    assert (pred_dir / "raw_outputs").is_dir()
    assert not (pred_dir / "collated_predictions.pt").exists()


# ---------------------------------------------------------------- lmdb missing key


def test_lmdb_get_data_missing_key_raises_keyerror(tmp_path):
    env = write_lmdb(tmp_path / "x.lmdb")
    try:
        with env.begin(write=True) as txn:
            txn.put(b"k1", pickle.dumps({"a": 1}))
        with env.begin(write=False) as txn:
            assert get_data(txn, "k1") == {"a": 1}
            with pytest.raises(KeyError, match="not found") :
                get_data(txn, "missing")
    finally:
        env.close()


# ---------------------------------------------------------------- zeo++ runner


def test_run_zeo_missing_binary_is_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(zeopp_utils, "ZEO_PATH", tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match=r"Zeo\+\+ executable not found") :
        zeopp_utils._run_zeo(["-ha"])


def test_run_zeo_checks_exit_code(tmp_path, monkeypatch):
    dummy = tmp_path / "network"
    dummy.write_text("")
    monkeypatch.setattr(zeopp_utils, "ZEO_PATH", dummy)
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs

    monkeypatch.setattr(zeopp_utils.subprocess, "run", fake_run)
    zeopp_utils._run_zeo(["-ha", "-res", "out.cssr", "in.cif"])
    assert captured["cmd"][0] == str(dummy)
    assert captured["kwargs"]["check"] is True
    assert captured["kwargs"]["capture_output"] is True


def test_run_zeo_failure_includes_stderr(tmp_path, monkeypatch):
    dummy = tmp_path / "network"
    dummy.write_text("")
    monkeypatch.setattr(zeopp_utils, "ZEO_PATH", dummy)

    def failing_run(cmd, **kwargs):
        raise zeopp_utils.subprocess.CalledProcessError(3, cmd, output="", stderr="boom")

    monkeypatch.setattr(zeopp_utils.subprocess, "run", failing_run)
    with pytest.raises(RuntimeError, match=r"Zeo\+\+ failed.*boom") :
        zeopp_utils._run_zeo(["-ha"])


# ---------------------------------------------------------------- predict checkpoint validation


def test_predict_validates_checkpoint_path(tmp_path):
    from omegaconf import OmegaConf

    from src.predict import predict

    with pytest.raises(ValueError, match="ckpt_path is required") :
        predict(OmegaConf.create({"ckpt_path": None}))
    with pytest.raises(FileNotFoundError, match="Checkpoint not found") :
        predict(OmegaConf.create({"ckpt_path": str(tmp_path / "missing.ckpt")}))
