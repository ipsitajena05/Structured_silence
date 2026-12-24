"""One call to seed everything that is installed."""

import random

import numpy as np


def set_all_seeds(seed: int) -> None:
    """Seed Python, NumPy and (if installed) torch. The model server takes its seed per request."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
