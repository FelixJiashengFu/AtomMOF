"""CPU smoke test + coarse profile of AtomMOF hot paths (synthetic data, tiny model, no checkpoints).

Usage: python docs/profile_cpu.py [N_ATOMS]   (fairchem is stubbed out; it is not needed here)
"""
import sys, time, types, statistics
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
for name in ["fairchem", "fairchem.core", "fairchem.core.units", "fairchem.core.units.mlip_unit",
             "fairchem.core.datasets", "fairchem.core.datasets.atomic_data"]:
    m = types.ModuleType(name); sys.modules[name] = m
sys.modules["fairchem.core.units.mlip_unit"].load_predict_unit = None
sys.modules["fairchem.core.datasets"].data_list_collater = None
sys.modules["fairchem.core.datasets.atomic_data"].AtomicData = None

import numpy as np, torch
from src.models.simple.flow import AtomFlowMatching
from src.data.prior.prior_sampler import PriorSampler, CartCoordsSampler, LatticeSampler
from src.data.bwdb_datamodule import collate_fn
from src.models.loss.mic_dist import mic_pairwise_dist
from src.models.energy.atomic_overlap import AtomicOverlapEnergy
from src.evaluation.cell import cell_matrix
from pymatgen.core import Structure, Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher

torch.manual_seed(0); np.random.seed(0)
N, NB = int(sys.argv[1]) if len(sys.argv) > 1 else 200, 12

def fake_item(n):
    lat = torch.tensor([14.0, 15.0, 16.0, 90.0, 95.0, 90.0])
    cell = torch.tensor(cell_matrix(lat.numpy(), "bwdb"), dtype=torch.float32)
    frac = torch.rand(n, 3)
    cart = frac @ cell
    blk = torch.arange(n) % NB
    nb = n // 2
    return {"ref_pos": torch.randn(n, 3), "ref_element": torch.randint(1, 30, (n,)),
            "ref_charge": torch.zeros(n), "ref_chirality": torch.zeros(n, dtype=torch.long),
            "block_index": blk, "block_type": (blk % 2), "bond_indices": torch.randint(0, n, (2, nb)),
            "bond_types": torch.randint(1, 4, (nb,)), "atom_to_token": torch.eye(n), "token_to_rep_atom": torch.eye(n),
            "cart_coords": cart - cart.mean(0), "frac_coords": frac, "lattice": lat, "cell": cell}

prior = PriorSampler([CartCoordsSampler(3.0, True), LatticeSampler((2.55, 2.75, 2.96), (0.37, 0.30, 0.31))])
def timeit(fn, k=3):
    ts = []
    for _ in range(k):
        t0 = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts), r

items = []
for _ in range(2):
    it = fake_item(N); it.update(prior.sample(it)); items.append(it)
t_col, batch = timeit(lambda: collate_fn(items))
model = AtomFlowMatching(dict(atom_s=64, atom_z=32, token_s=64, token_z=32, atom_feature_dim=10,
    atom_encoder_depth=1, atom_encoder_heads=4, atom_encoder_positional_encoding=False,
    token_transformer_depth=2, token_transformer_heads=4, atom_decoder_depth=1, atom_decoder_heads=4,
    attention_impl="pytorch"), prior_sampler=prior, coordinate_augmentation=False)
model.eval()
t_fwd, out = timeit(lambda: model.forward(batch))
loss = model.compute_loss(batch, out, loss_type="l1")
t_samp, s = timeit(lambda: model.sample(atom_mask=batch["atom_pad_mask"], num_sampling_steps=10, feats=batch), k=1)
t_sde, s2 = timeit(lambda: model.sample(atom_mask=batch["atom_pad_mask"], num_sampling_steps=10, use_sde_coords=True, feats=batch), k=1)
t_mic, _ = timeit(lambda: mic_pairwise_dist(batch["cart_coords"], batch["lattice"], "bwdb"))
ov = AtomicOverlapEnergy("bwdb")
t_ov, e = timeit(lambda: ov(batch["cart_coords"], batch["lattice"], batch["ref_element"], batch["atom_pad_mask"]))
# StructureMatcher: GT vs slightly perturbed GT
b0 = items[0]
gt = Structure(Lattice(cell_matrix(b0["lattice"].numpy(), "bwdb")), b0["ref_element"].numpy(), b0["cart_coords"].numpy(), coords_are_cartesian=True)
pr = Structure(Lattice(cell_matrix(b0["lattice"].numpy(), "bwdb")), b0["ref_element"].numpy(),
               b0["cart_coords"].numpy() + 0.05 * np.random.randn(N, 3), coords_are_cartesian=True)
m = StructureMatcher(stol=0.5, ltol=0.3, angle_tol=10)
t_sm, rms = timeit(lambda: m.get_rms_dist(gt, pr), k=1)
print(f"N={N} | loss keys={sorted(loss)} coord_loss={loss['coord_loss'].mean():.3f} | sample shape={tuple(s['sampled_atom_coords'].shape)} finite={torch.isfinite(s2['sampled_atom_coords']).all().item()}")
print(f"collate {t_col*1e3:.1f} ms | train fwd(tiny model, B=2) {t_fwd*1e3:.1f} ms | ODE 10 steps {t_samp*1e3:.1f} ms | SDE 10 steps {t_sde*1e3:.1f} ms")
print(f"mic_pairwise_dist {t_mic*1e3:.1f} ms | overlap energy {t_ov*1e3:.1f} ms | StructureMatcher 1 pair {t_sm*1e3:.1f} ms rms={rms[0] if rms else None}")
