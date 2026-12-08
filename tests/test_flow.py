"""Prior, training forward/loss and ODE/SDE/FK sampling on a tiny model."""
import pytest
import torch

from src.models.modules.utils import center_random_augmentation

from conftest import make_item, make_prior


def _masked_mean(x, mask):
    return (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)


def test_prior_shapes_and_ranges():
    item = make_item(30)
    assert item["cart_coords_0"].shape == (30, 3)
    assert torch.allclose(item["cart_coords_0"].mean(0), torch.zeros(3), atol=1e-5)
    lattice = item["lattice_0"]
    assert lattice.shape == (6,)
    assert (lattice[:3] > 0).all()
    assert ((lattice[3:] >= 60) & (lattice[3:] <= 120)).all()


def test_prior_coordinate_std_is_three_angstrom():
    data = {"cart_coords": torch.zeros(1, 20000, 3), "atom_mask": torch.ones(1, 20000)}
    x0 = make_prior().sample(data)["cart_coords_0"]
    # `variance: 3.0` in the config is used as a standard deviation
    assert x0.std().item() == pytest.approx(3.0, rel=0.03)


def test_collate_pads_and_masks(batch):
    assert batch["cart_coords"].shape == (2, 23, 3)
    assert batch["atom_pad_mask"].sum(1).tolist() == [23, 17]
    assert batch["bond_types"].shape == (2, 23, 23)
    assert torch.equal(batch["bond_types"], batch["bond_types"].transpose(1, 2))


def test_training_forward_and_l1_loss(tiny_flow, batch):
    tiny_flow.train()
    out = tiny_flow(batch)
    assert out["denoised_atom_coords"].shape == batch["cart_coords"].shape
    assert out["denoised_lattice"].shape == (2, 6)
    losses = tiny_flow.compute_loss(batch, out, loss_type="l1")
    for name in ("coord_loss", "length_loss", "angle_loss"):
        assert losses[name].shape == (2,)
        assert torch.isfinite(losses[name]).all()

    # coord_loss is the L1 error summed over xyz and averaged over the real atoms of each sample
    mask = batch["atom_pad_mask"]
    err = (out["denoised_atom_coords"] - batch["cart_coords"]).abs().sum(-1)
    expected = (err * mask).sum(1) / mask.sum(1)
    torch.testing.assert_close(losses["coord_loss"], expected, rtol=1e-4, atol=1e-4)

    # backward reaches the network
    (losses["coord_loss"].mean() + losses["length_loss"].mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in tiny_flow.parameters())


def test_dist_loss_runs(tiny_flow_fixed_lattice, batch):
    tiny_flow = tiny_flow_fixed_lattice
    tiny_flow.data_name = "bwdb"
    out = tiny_flow(batch)
    losses = tiny_flow.compute_loss(batch, out, loss_type="l1", use_dist_loss=True)
    assert torch.isfinite(losses["dist_loss"]).all()


@pytest.mark.parametrize("use_sde", [False, True])
def test_sampling_shapes_padding_and_centering(tiny_flow, batch, use_sde):
    out = tiny_flow.sample(
        atom_mask=batch["atom_pad_mask"], num_sampling_steps=4, multiplicity=3,
        use_sde_coords=use_sde, return_trajectory=True, feats=batch,
    )
    coords, lattice = out["sampled_atom_coords"], out["sampled_lattice"]
    assert coords.shape == (6, 23, 3) and lattice.shape == (6, 6)
    assert torch.isfinite(coords).all() and torch.isfinite(lattice).all()
    mask = batch["atom_pad_mask"].repeat_interleave(3, 0)
    # Padding atoms stay at the origin up to the final re-centring, which shifts every row
    assert coords[mask == 0].abs().max() < 1e-5
    torch.testing.assert_close(_masked_mean(coords, mask), torch.zeros(6, 3), atol=1e-4, rtol=0)
    assert out["coord_trajectory"].shape == (5, 6, 23, 3)


def test_fk_steering_with_overlap_energy(tiny_flow_fixed_lattice, batch):
    tiny_flow = tiny_flow_fixed_lattice
    steering_args = dict(
        fk_steering=True, num_particles=4, fk_lambda=2.0, fk_resampling_interval=1,
        fk_start_time=0.0, potential_mode="immediate", energy_fn="atomic_overlap",
        tolerance=0.8, data="bwdb",
    )
    out = tiny_flow.sample(
        atom_mask=batch["atom_pad_mask"], num_sampling_steps=3, multiplicity=1,
        steering_args=steering_args, return_trajectory=True, feats=batch,
    )
    # batch 2 x particles 4
    assert out["sampled_atom_coords"].shape == (8, 23, 3)
    assert out["final_energy"].shape == (8,)
    assert torch.isfinite(out["final_energy"]).all()
    # 3 resampling steps + the final energy
    assert out["energy_trajectory"].shape == (8, 4)


@pytest.mark.parametrize("mode", ["difference", "max", "sum"])
def test_fk_potential_modes(tiny_flow_fixed_lattice, batch, mode):
    tiny_flow = tiny_flow_fixed_lattice
    steering_args = dict(
        fk_steering=True, num_particles=2, fk_lambda=1.0, fk_resampling_interval=1,
        fk_start_time=0.0, potential_mode=mode, energy_fn="atomic_overlap", tolerance=0.8, data="bwdb",
    )
    out = tiny_flow.sample(atom_mask=batch["atom_pad_mask"], num_sampling_steps=3, steering_args=steering_args, feats=batch)
    assert torch.isfinite(out["sampled_atom_coords"]).all()


def test_center_random_augmentation_preserves_shape_and_centre():
    x = torch.randn(2, 10, 3) + 5.0
    mask = torch.ones(2, 10)
    y = center_random_augmentation(x, mask, augmentation=False, centering=True)
    torch.testing.assert_close(y.mean(1), torch.zeros(2, 3), atol=1e-5, rtol=0)
    # pairwise distances are untouched by a random rotation
    z = center_random_augmentation(x, mask, augmentation=True, centering=True)
    torch.testing.assert_close(torch.cdist(z, z), torch.cdist(x, x), atol=1e-4, rtol=1e-4)
