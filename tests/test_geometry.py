"""Cell orientation, minimum-image distances and the overlap penalty."""
import numpy as np
import pytest
import torch
from ase.geometry import cellpar_to_cell
from pymatgen.core import Lattice, Structure

from src.evaluation.cell import cell_matrix
from src.models.energy.atomic_overlap import AtomicOverlapEnergy
from src.models.loss.mic_dist import lattice_params_to_matrix_for, mic_pairwise_dist

from conftest import TRICLINIC

PARAMS = [TRICLINIC, np.array([14.0, 14.0, 20.0, 90.0, 90.0, 120.0]), np.array([9.0, 13.0, 15.0, 90.0, 90.0, 90.0])]


@pytest.mark.parametrize("params", PARAMS)
def test_cell_matrix_conventions(params):
    np.testing.assert_allclose(cell_matrix(params, "bwdb"), Lattice.from_parameters(*params).matrix, atol=1e-10)
    np.testing.assert_allclose(cell_matrix(params, "odac25"), cellpar_to_cell(params), atol=1e-10)
    # Both orientations describe the same lattice parameters
    for data in ("bwdb", "odac25"):
        np.testing.assert_allclose(Lattice(cell_matrix(params, data)).parameters, params, atol=1e-8)


@pytest.mark.parametrize("data", ["bwdb", "odac25"])
@pytest.mark.parametrize("params", PARAMS)
def test_torch_cell_matches_numpy(params, data):
    torch_cell = lattice_params_to_matrix_for(torch.tensor(params, dtype=torch.float64)[None], data)[0]
    np.testing.assert_allclose(torch_cell.numpy(), cell_matrix(params, data), atol=1e-6)


@pytest.mark.parametrize("data", ["bwdb", "odac25"])
@pytest.mark.parametrize("params", PARAMS)
def test_mic_distances_match_pymatgen(params, data):
    rng = np.random.default_rng(1)
    cell = cell_matrix(params, data)
    cart = rng.random((20, 3)) @ cell
    ours = mic_pairwise_dist(
        torch.tensor(cart)[None], torch.tensor(params)[None], data
    )[0].numpy()
    ref = Structure(Lattice(cell), ["C"] * 20, cart, coords_are_cartesian=True).distance_matrix
    np.testing.assert_allclose(ours, ref, atol=1e-5)


def test_overlap_energy_matches_brute_force():
    params = np.array([12.0, 12.0, 12.0, 90.0, 90.0, 90.0])
    cell = cell_matrix(params, "bwdb")
    rng = np.random.default_rng(2)
    z = np.array([6, 8, 1, 30, 6, 6, 8, 1])
    cart = rng.random((len(z), 3)) @ cell * 0.3  # crowded on purpose
    energy_fn = AtomicOverlapEnergy(data="bwdb", tolerance=0.8)
    mask = torch.ones(1, len(z))
    energy = energy_fn(torch.tensor(cart)[None], torch.tensor(params)[None], torch.tensor(z)[None], mask)

    d = Structure(Lattice(cell), z.tolist(), cart, coords_are_cartesian=True).distance_matrix
    r = energy_fn.radii_lookup[torch.tensor(z)].numpy()
    expected = sum(
        max(0.0, 0.8 * (r[i] + r[j]) - d[i, j]) ** 2 for i in range(len(z)) for j in range(i + 1, len(z))
    )
    assert expected > 0
    assert energy.item() == pytest.approx(expected, rel=1e-5)


def test_overlap_energy_ignores_padding():
    params = torch.tensor([[12.0, 12.0, 12.0, 90.0, 90.0, 90.0]])
    coords = torch.zeros(1, 3, 3)  # padded atoms sit on top of each other at the origin
    coords[0, 0] = torch.tensor([3.0, 3.0, 3.0])
    z = torch.tensor([[6, 6, 6]])
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    assert AtomicOverlapEnergy(data="bwdb")(coords, params, z, mask).item() == 0.0
