"""Prediction collation (incl. the FK best-particle pick) and RMSD evaluation."""
import numpy as np
import torch

from src.evaluation.cell import cell_matrix
from src.evaluation.collate_predictions import split_batch_predictions
from src.evaluation.rmsd import compute_rmsd


def _batch_predictions(batch_size=2, multiplicity=1, particles=1, n=5, energies=None):
    total = batch_size * multiplicity * particles
    coords = torch.arange(total, dtype=torch.float32)[:, None, None].expand(total, n, 3).clone()
    pred = {
        "exception": False,
        "generated_coords": coords,
        "generated_lattices": torch.arange(total, dtype=torch.float32)[:, None].expand(total, 6).clone(),
        "atom_types": torch.full((batch_size, n), 6),
        "atom_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])[:batch_size],
        "atom_block_type": torch.zeros(batch_size, n, dtype=torch.long),
        "true_coords": torch.zeros(batch_size, n, 3),
        "true_lattices": torch.zeros(batch_size, 6),
    }
    if energies is not None:
        pred["final_energy"] = torch.tensor(energies, dtype=torch.float32)
        pred["num_particles"] = particles
    return pred


def test_collate_without_steering_splits_samples_and_removes_padding():
    out = split_batch_predictions(_batch_predictions(multiplicity=3), [10, 11])
    assert set(out) == {10, 11}
    assert out[10]["generated_coords"].shape == (3, 4, 3)  # padding atom removed
    assert out[11]["generated_coords"].shape == (3, 5, 3)
    # sample order is (b m): input 0 gets rows 0,1,2
    assert out[10]["generated_coords"][:, 0, 0].tolist() == [0.0, 1.0, 2.0]


def test_collate_with_steering_keeps_lowest_energy_particle():
    # batch 2, multiplicity 1, 3 particles -> rows (b k); lowest energy per input is row 1 and row 5
    energies = [0.5, -1.0, 0.2, 0.3, 0.1, -0.4]
    out = split_batch_predictions(_batch_predictions(particles=3, energies=energies), [0, 1])
    assert out[0]["generated_coords"].shape == (1, 4, 3)
    assert out[0]["generated_coords"][0, 0, 0].item() == 1.0
    assert out[1]["generated_coords"][0, 0, 0].item() == 5.0


def test_collate_exception_batch():
    assert split_batch_predictions({"exception": True}, [3, 4]) == {3: None, 4: None}


def _pred_dict(params, data, noise=0.0, block_type=None):
    rng = np.random.default_rng(0)
    n = 30
    cart = rng.random((n, 3)) @ cell_matrix(params, data)
    pred = cart + noise * rng.standard_normal((n, 3))
    return {
        "atom_types": torch.tensor([6] * 20 + [8] * 10),
        "atom_block_type": torch.zeros(n, dtype=torch.long) if block_type is None else block_type,
        "generated_coords": torch.tensor(pred)[None],
        "generated_lattice": torch.tensor(params)[None],
        "true_coords": torch.tensor(cart),
        "true_lattice": torch.tensor(params),
    }


def test_rmsd_identical_structure_matches_in_both_orientations():
    params = np.array([10.0, 11.0, 12.0, 80.0, 95.0, 105.0])
    for data in ("bwdb", "odac25"):
        rmsd, n = compute_rmsd(_pred_dict(params, data), num_samples=1, data=data)
        assert n == 30
        assert rmsd[0] < 1e-6


def test_rmsd_is_sensitive_to_the_cell_orientation():
    """The v1.1.0 bug: reading BWDB coordinates with the ASE cell breaks periodic matches.

    The prediction is the ground truth with some atoms moved by a lattice vector (a periodic
    image, so the same crystal). Read with the right cell it matches; read with the other
    orientation the shifted atoms no longer land on their images.
    """
    params = np.array([10.0, 11.0, 12.0, 80.0, 95.0, 105.0])
    d = _pred_dict(params, "bwdb")
    shift = torch.tensor(cell_matrix(params, "bwdb")[0])
    d["generated_coords"][0, :10] += shift
    right, _ = compute_rmsd(d, num_samples=1, data="bwdb")
    wrong, _ = compute_rmsd(d, num_samples=1, data="odac25")
    assert right[0] < 1e-6
    assert np.isnan(wrong[0]) or wrong[0] > 1e-3


def test_rmsd_drops_adsorbate_atoms_by_default():
    params = np.array([10.0, 11.0, 12.0, 90.0, 90.0, 90.0])
    block_type = torch.tensor([0] * 26 + [3] * 4)  # 3 == ADSORBATE
    d = _pred_dict(params, "bwdb", block_type=block_type)
    assert compute_rmsd(d, 1, "bwdb")[1] == 26
    assert compute_rmsd(d, 1, "bwdb", **{_flag(): False})[1] == 30


def _flag():
    import inspect
    params = inspect.signature(compute_rmsd).parameters
    return "remove_adsorbate" if "remove_adsorbate" in params else "remove_solvent"
