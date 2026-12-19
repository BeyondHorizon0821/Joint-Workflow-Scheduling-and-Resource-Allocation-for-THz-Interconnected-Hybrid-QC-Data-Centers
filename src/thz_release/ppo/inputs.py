"""Local actor inputs for the four-QPU journal simulation.

The 24 observation fields follow the batched training environment. Replace
stage with its seven indicators, preserving the other 23 fields in order.
"""

from functools import lru_cache

import torch

# Fixed denominators for x[..., 1:24]. No statistics from the current batch.
_UNITS = (
    1,
    25,
    25,  # loop flag, maximum rounds, round index
    50,
    50,  # accumulated utility, stopping threshold
    1_000_000,
    100_000_000,  # forward and return queues in bits
    3,
    8,
    2,  # pre, execution and post slots
    32,
    1_000_000,
    1,  # measurement width, reference shots, fidelity
    15,
    25,  # return and round deadlines
    15,
    25,  # elapsed return and round times
    8,
    1,  # reference execution slots, blockage
    20,
    20,
    20,
    20,  # each subband's SNR in dB
)
FEATURES = 7 + len(_UNITS)


@lru_cache(maxsize=None)
def _constants(device, dtype):
    # Keep the two small, read-only tensors on device across rollout steps.
    stages = torch.arange(7, device=device, dtype=dtype)
    scales = torch.tensor([1.0 / unit for unit in _UNITS], device=device, dtype=dtype)
    return stages, scales


def features(x: torch.Tensor) -> torch.Tensor:
    """Map floating observations [..., 4, 24] to local inputs [..., 4, 30]."""
    stages, scales = _constants(x.device, x.dtype)
    flags = (x[..., :1] == stages).to(dtype=x.dtype)
    return torch.cat((flags, x[..., 1:] * scales), dim=-1)
