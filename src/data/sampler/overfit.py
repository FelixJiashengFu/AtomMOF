import math
import random
from torch.utils.data.sampler import Sampler


class OverfitSampler(Sampler):
    def __init__(self, num_samples: int, dataset_len: int, seed: int = None):
        if dataset_len <= 0:
            raise ValueError(f"OverfitSampler needs a non-empty dataset, got dataset_len={dataset_len}.")
        if num_samples < 0:
            raise ValueError(f"OverfitSampler needs num_samples >= 0, got {num_samples}.")
        self.num_samples = num_samples
        self.dataset_len = dataset_len
        # Optional seed for reproducibility; None keeps the previous behaviour
        # (global ``random`` module, seeded by L.seed_everything in training).
        self.seed = seed

    def __iter__(self):
        idx_list = list(range(self.dataset_len))
        num_repeats = math.ceil(self.num_samples / self.dataset_len)
        full_list = (idx_list * num_repeats)[:self.num_samples]
        rng = random.Random(self.seed) if self.seed is not None else random
        return iter(rng.sample(full_list, len(full_list)))

    def __len__(self):
        return self.num_samples
