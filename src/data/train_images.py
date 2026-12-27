"""Training samples without a CPU-warped reference: the training scripts warp it on the GPU (src/data/warp_gpu.py)."""

import numpy as np
from torch.utils.data import Dataset, Subset

from src.data.dataset import ColorizationDataset, find_image, read_image


def dataset_ids(ds) -> list[str] | None:
    """Ids without reading images: ColorizationDataset.ids, through a Subset if needed. None if `ds` has no ids."""
    if isinstance(ds, Subset):
        ids = dataset_ids(ds.dataset)
        return None if ids is None else [ids[i] for i in ds.indices]
    ids = getattr(ds, "ids", None)
    return list(ids) if ids is not None else None


class TrainImages(Dataset):
    """Base class: subclasses return only the parts a model needs from `load(image_id)`, so the loader skips the
    slow CPU warp. Anything that isn't a ColorizationDataset (e.g. the test fakes) goes through `convert(sample)`."""

    def __init__(self, base):
        self.base = base
        self.inner = base.dataset if isinstance(base, Subset) else base
        self.ids = dataset_ids(base) if isinstance(self.inner, ColorizationDataset) else None

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        return self.convert(self.base[idx]) if self.ids is None else self.load(self.ids[idx])

    def read(self, kind: str, image_id: str) -> np.ndarray:
        return read_image(find_image(self.inner.root, kind, image_id), gray=kind == "sketch")

    def load(self, image_id: str) -> dict:
        raise NotImplementedError

    def convert(self, sample: dict) -> dict:
        raise NotImplementedError
