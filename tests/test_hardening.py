"""Checks for the fork's hardening changes: configs, SDE score, FK warnings, MLIP path, scripts."""
import os
import shutil
import subprocess
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import ROOT, TRICLINIC


# ------------------------------------------------------------------ Hydra configs

@pytest.fixture
def compose(monkeypatch):
    pytest.importorskip("hydra_plugins.hydra_colorlog")
    from hydra import compose as hydra_compose, initialize_config_dir

    monkeypatch.setenv("PROJECT_ROOT", str(ROOT))

    def _compose(name, overrides=()):
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
            return hydra_compose(config_name=name, overrides=list(overrides))

    return _compose


@pytest.mark.parametrize("data", ["bwdb", "odac25"])
def test_train_config_composes(compose, data):
    cfg = compose("train.yaml", [f"data={data}"])
    assert cfg.data.lmdb_suffix == data
    assert cfg.model.training_args.coord_loss_weight == 1.0
    assert cfg.model.training_args.angle_loss_weight == 0.01


def test_predict_config_has_hardening_options(compose):
    cfg = compose("predict.yaml", ["ckpt_path=x.ckpt"])
    assert cfg.predict_args.correct_sde_score is False  # released behaviour by default
    assert cfg.predict_args.steering_args.mlip_ckpt_path.endswith("esen_sm_odac25_full.pt")


def test_no_template_leftovers():
    for path in ["configs/eval.yaml", "configs/experiment/example.yaml", "configs/hparams_search/mnist_optuna.yaml"]:
        assert not (ROOT / path).exists(), path
    for path in (ROOT / "configs").rglob("*.yaml"):
        assert "mnist" not in path.read_text(), path


# ------------------------------------------------------------------ SDE score

def test_coord_prior_std_read_from_prior(tiny_flow):
    assert tiny_flow.coord_prior_std() == pytest.approx(3.0)


def test_correct_sde_score_changes_only_the_sde(tiny_flow, batch):
    def run(**kw):
        torch.manual_seed(1)
        return tiny_flow.sample(atom_mask=batch["atom_pad_mask"], num_sampling_steps=4, feats=batch, **kw)

    ode_a = run(use_sde_coords=False, correct_sde_score=False)["sampled_atom_coords"]
    ode_b = run(use_sde_coords=False, correct_sde_score=True)["sampled_atom_coords"]
    torch.testing.assert_close(ode_a, ode_b)  # the flag is a no-op for the ODE

    sde_a = run(use_sde_coords=True, correct_sde_score=False)["sampled_atom_coords"]
    sde_b = run(use_sde_coords=True, correct_sde_score=True)["sampled_atom_coords"]
    assert not torch.allclose(sde_a, sde_b)


def _gaussian_sde_std(score_scale, sigma=3.0, data_std=1.0, steps=200, n=200_000, seed=0):
    """1-D linear-path SDE with the exact x1-predictor for Gaussian data, as in AtomFlowMatching.sample."""
    rng = np.random.default_rng(seed)
    x = sigma * rng.standard_normal(n)
    for i in range(steps):
        t, dt = i / steps, 1.0 / steps
        x1hat = t * data_std**2 / ((1 - t) ** 2 * sigma**2 + t**2 * data_std**2) * x
        v = (x1hat - x) / (1 - t + 1e-5)
        score = score_scale * (t * v - x) / (1 - t + 1e-6)
        g2 = 0.5 * (1 - t)
        x = x + (v + 0.5 * g2 * score) * dt + np.sqrt(g2 * dt) * rng.standard_normal(n)
    return x.std()


def test_score_scaling_matters_for_a_sigma3_prior():
    """Why correct_sde_score exists: with sigma = 3 the unscaled score shrinks the spread."""
    assert _gaussian_sde_std(score_scale=1.0 / 9.0) == pytest.approx(1.0, abs=0.03)
    assert _gaussian_sde_std(score_scale=1.0) < 0.8


# ------------------------------------------------------------------ FK steering guard rails

def _steering(**kw):
    args = dict(fk_steering=True, num_particles=2, fk_lambda=2.0, fk_resampling_interval=5,
                fk_start_time=0.8, potential_mode="immediate", energy_fn="atomic_overlap",
                tolerance=0.8, data="bwdb")
    args.update(kw)
    return args


def test_fk_warns_when_it_would_never_resample(tiny_flow_fixed_lattice, batch):
    with pytest.warns(UserWarning, match="never resampled"):
        tiny_flow_fixed_lattice.sample(atom_mask=batch["atom_pad_mask"], num_sampling_steps=10,
                                       steering_args=_steering(), feats=batch)


def test_fk_does_not_warn_with_enough_steps(tiny_flow_fixed_lattice, batch):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*never resampled.*")
        tiny_flow_fixed_lattice.sample(atom_mask=batch["atom_pad_mask"], num_sampling_steps=20,
                                       steering_args=_steering(fk_resampling_interval=2), feats=batch)


# ------------------------------------------------------------------ MLIP checkpoint path

@pytest.fixture
def fake_fairchem(monkeypatch):
    calls = {}
    names = ["fairchem", "fairchem.core", "fairchem.core.units", "fairchem.core.units.mlip_unit",
             "fairchem.core.datasets", "fairchem.core.datasets.atomic_data"]
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["fairchem.core.units.mlip_unit"].load_predict_unit = lambda path, device: calls.setdefault("load", (path, device))
    sys.modules["fairchem.core.datasets"].data_list_collater = None
    sys.modules["fairchem.core.datasets.atomic_data"].AtomicData = None
    monkeypatch.delitem(sys.modules, "src.models.energy.mlip", raising=False)
    return calls


def test_mlip_missing_checkpoint_has_a_clear_error(fake_fairchem, tmp_path, monkeypatch):
    monkeypatch.delenv("ATOMMOF_MLIP_CKPT", raising=False)
    from src.models.energy.mlip import MLIPEnergy
    with pytest.raises(FileNotFoundError, match="mlip_ckpt_path"):
        MLIPEnergy(data="bwdb", device="cpu", ckpt_path=str(tmp_path / "missing.pt"))


def test_mlip_checkpoint_from_argument_or_env(fake_fairchem, tmp_path, monkeypatch):
    ckpt = tmp_path / "esen.pt"
    ckpt.write_bytes(b"")
    from src.models.energy.mlip import MLIPEnergy
    MLIPEnergy(data="bwdb", device="cpu", ckpt_path=str(ckpt))
    assert fake_fairchem["load"] == (str(ckpt), "cpu")
    fake_fairchem.clear()
    monkeypatch.setenv("ATOMMOF_MLIP_CKPT", str(ckpt))
    MLIPEnergy(data="bwdb", device="cpu")
    assert fake_fairchem["load"] == (str(ckpt), "cpu")


# ------------------------------------------------------------------ data / evaluation

def test_optimal_transport_flag_warns(tmp_path):
    import pickle
    from src.data.bwdb_dataset import BWDBDataset
    from src.data.feature.featurizer import Featurizer

    (tmp_path / "x_train_metadata.pkl").write_bytes(pickle.dumps({b"0": {"num_atoms": 3}}))
    with pytest.warns(UserWarning, match="optimal_transport"):
        BWDBDataset(tmp_path / "x_train.lmdb", Featurizer(), optimal_transport=True)


def test_system_rmsd_uses_the_dataset_cell_orientation():
    from src.evaluation.cell import cell_matrix
    from src.evaluation.odac25.system_rmsd import tensor_to_structure

    coords = np.random.default_rng(0).random((6, 3)) * 5
    for data in ("bwdb", "odac25"):
        s = tensor_to_structure(np.array([6] * 6), coords, TRICLINIC, data=data)
        np.testing.assert_allclose(s.lattice.matrix, cell_matrix(TRICLINIC, data), atol=1e-8)
        np.testing.assert_allclose(s.cart_coords, coords, atol=1e-8)


# ------------------------------------------------------------------ training scripts

@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("dataset,stage3_epochs", [("bwdb", "100"), ("odac25", "500")])
def test_training_script_chains_stages(tmp_path, dataset, stage3_epochs):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    log = tmp_path / "calls.txt"
    (fake_bin / "python").write_text(
        "#!/bin/bash\n"
        'task=$(printf "%s\\n" "$@" | sed -n "s/^task_name=//p")\n'
        f'echo "$PWD|$*" >> "{log}"\n'
        'd="$CHECKPOINT_ROOT/$task/runs/2026-01-01_00-00-00/checkpoints"; mkdir -p "$d"; touch "$d/last.ckpt"\n'
    )
    (fake_bin / "python").chmod(0o755)
    env = dict(os.environ, PATH=f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
               CHECKPOINT_ROOT=str(tmp_path / "ckpt"), GPUS="1")
    env.pop("PROJECT_ROOT", None)
    out = subprocess.run(["bash", str(ROOT / "scripts" / f"{dataset}_train.sh")], cwd=tmp_path,
                         env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    calls = log.read_text().strip().splitlines()
    assert len(calls) == 3
    assert all(Path(c.split("|")[0]).resolve() == ROOT.resolve() for c in calls)  # runs from the repo root
    assert "pretrained_ckpt_path" not in calls[0]
    assert f"vanilla_{dataset}/runs" in calls[1] and f"vanilla_{dataset}_finetune-1/runs" in calls[2]
    assert f"trainer.max_epochs={stage3_epochs}" in calls[2]

    log.unlink()
    env["START_STAGE"] = "3"
    out = subprocess.run(["bash", str(ROOT / "scripts" / f"{dataset}_train.sh")], cwd=tmp_path,
                         env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert len(log.read_text().strip().splitlines()) == 1
