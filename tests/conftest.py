"""Shared fixtures for the CPU test suite: synthetic MOF-like inputs and a tiny model.

No checkpoints, datasets, GPUs or fairchem are needed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.bwdb_datamodule import collate_fn  # noqa: E402
from src.data.prior.prior_sampler import CartCoordsSampler, LatticeSampler, PriorSampler  # noqa: E402
from src.evaluation.cell import cell_matrix  # noqa: E402
from src.models.simple.flow import AtomFlowMatching  # noqa: E402

TRICLINIC = np.array([10.0, 11.0, 12.0, 80.0, 95.0, 105.0])


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def make_prior():
    return PriorSampler([
        CartCoordsSampler(variance=3.0, center=True),
        LatticeSampler(length_loc=(2.55, 2.75, 2.96), length_scale=(0.37, 0.30, 0.31)),
    ])


def make_item(n_atoms: int, n_blocks: int = 4, lattice=TRICLINIC, data: str = "bwdb") -> dict:
    """One featurised structure, shaped like Featurizer.process output plus the prior."""
    lattice = torch.tensor(lattice, dtype=torch.float32)
    cell = torch.tensor(cell_matrix(lattice.numpy(), data), dtype=torch.float32)
    frac = torch.rand(n_atoms, 3)
    cart = frac @ cell
    block_index = torch.arange(n_atoms) % n_blocks
    n_bonds = n_atoms // 2
    item = {
        "ref_pos": torch.randn(n_atoms, 3),
        "ref_element": torch.randint(1, 30, (n_atoms,)),
        "ref_charge": torch.zeros(n_atoms),
        "ref_chirality": torch.zeros(n_atoms, dtype=torch.long),
        "block_index": block_index,
        "block_type": block_index % 4,
        "bond_indices": torch.randint(0, n_atoms, (2, n_bonds)),
        "bond_types": torch.randint(1, 5, (n_bonds,)),
        "atom_to_token": torch.eye(n_atoms),
        "token_to_rep_atom": torch.eye(n_atoms),
        "cart_coords": cart - cart.mean(0),
        "frac_coords": frac,
        "lattice": lattice,
        "cell": cell,
    }
    item.update(make_prior().sample(item))
    return item


@pytest.fixture
def batch():
    """Two structures of different size, so padding is exercised."""
    return collate_fn([make_item(23), make_item(17)])


@pytest.fixture
def tiny_flow():
    flow_model_args = dict(
        atom_s=32, atom_z=16, token_s=32, token_z=16, atom_feature_dim=10,
        atom_encoder_depth=1, atom_encoder_heads=2, atom_encoder_positional_encoding=False,
        token_transformer_depth=1, token_transformer_heads=2,
        atom_decoder_depth=1, atom_decoder_heads=2, attention_impl="pytorch",
    )
    model = AtomFlowMatching(flow_model_args, prior_sampler=make_prior(), coordinate_augmentation=False)
    return model.eval()


@pytest.fixture
def tiny_flow_fixed_lattice(tiny_flow):
    """tiny_flow whose lattice head is replaced by a fixed, valid cell.

    The output heads are zero-initialised, so an untrained model predicts a degenerate (all-zero)
    lattice, and anything that needs a cell (MIC distances, the overlap energy in FK steering)
    would fail on a singular matrix. A trained model does not have this problem.
    """
    original = tiny_flow.preconditioned_network_forward

    def forward(noised_atom_coords, noised_lattice, time, network_condition_kwargs, training=True):
        coords, lattice = original(noised_atom_coords, noised_lattice, time, network_condition_kwargs, training)
        fixed = torch.tensor(TRICLINIC, dtype=lattice.dtype, device=lattice.device)
        return coords, fixed.expand_as(lattice).clone()

    tiny_flow.preconditioned_network_forward = forward
    return tiny_flow
