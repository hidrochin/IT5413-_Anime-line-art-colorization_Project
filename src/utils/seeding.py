"""The single source of evaluation seeds, and how a seed becomes randomness (same rule for every model)."""

import random

import numpy as np
import torch

SEEDS = [0, 1, 2, 3, 4]


def sample_generators(batch: int, seed: int) -> list[torch.Generator]:
    """One CPU generator per sample, all seeded with `seed`: an output depends only on (sketch, reference, seed),
    not on its batch neighbours or the GPU."""
    return [torch.Generator("cpu").manual_seed(seed) for _ in range(batch)]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
