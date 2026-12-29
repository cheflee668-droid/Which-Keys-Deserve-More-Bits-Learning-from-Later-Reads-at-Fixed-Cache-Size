"""NumPy reference for Paired. See experiments/plan38.py and pack38.py for GPU code."""

import numpy as np


def read_cost(probability, logit_change):
    """Compute a [channels, 3] cost matrix for one head.

    probability[reader, token] is native attention on the sealed tokens.
    Rows may sum to less than one because the open suffix also receives mass.
    logit_change[reader, token, channel, width_index] is the change from
    quantizing one channel at 1, 2 or 3 bits. Inputs may be batched over
    readers by summing the returned matrices.
    """
    p = np.asarray(probability, dtype=np.float64)
    z = np.asarray(logit_change, dtype=np.float64)
    if p.ndim != 2 or z.ndim != 4 or z.shape[:2] != p.shape or z.shape[-1] != 3:
        raise ValueError("Expected [R, T] probabilities and [R, T, D, 3] changes")
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p.sum(1) > 1 + 1e-5):
        raise ValueError("Invalid native attention mass")
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite logit change")
    # A masked token has no effect, even for large positive changes.
    z = np.where(p[..., None, None] == 0, 0.0, z)
    with np.errstate(over="raise", invalid="raise"):
        return (p[..., None, None] * (np.expm1(z) - z)).sum(axis=(0, 1))


def allocate(cost):
    """Minimize additive cost at exactly two bits per channel on average.

    Accept [channels, 3] or [heads, channels, 3]. The last axis lists the
    candidate costs in ascending width order. Each head has its own budget.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim not in (2, 3) or cost.shape[-1] != 3 or not cost.size:
        raise ValueError("Expected a nonempty [D, 3] or [H, D, 3] cost array")
    if not np.isfinite(cost).all():
        raise ValueError("Nonfinite candidate cost")
    channels = cost.shape[-2]
    cost_by_head = cost.reshape(-1, channels, 3)
    heads = len(cost_by_head)
    # State s counts bits spent beyond a one-bit minimum per channel.
    best = np.full((heads, channels + 1), np.inf)
    best[:, 0] = 0.0
    trace = np.empty((channels, heads, channels + 1), dtype=np.uint8)
    for j in range(channels):
        choices = np.full((3, heads, channels + 1), np.inf)
        for extra in range(min(3, channels + 1)):
            choices[extra, :, extra:] = (
                best[:, : channels + 1 - extra] + cost_by_head[:, j, extra, None]
            )
        # The first minimum matches the GPU experiment's tie break.
        trace[j] = choices.argmin(axis=0)
        best = choices.min(axis=0)

    widths = np.empty((heads, channels), dtype=np.uint8)
    remaining = np.full(heads, channels)
    for j in reversed(range(channels)):
        extra = trace[j, np.arange(heads), remaining]
        widths[:, j] = 1 + extra
        remaining -= extra
    if remaining.any():
        raise RuntimeError("Inconsistent allocation traceback")
    return widths.reshape(cost.shape[:-1])


def _partners(widths):
    widths = np.asarray(widths)
    if widths.ndim != 1 or not widths.size or not np.isin(widths, [1, 2, 3]).all():
        raise ValueError("Expected a single head with widths in {1, 2, 3}")
    donor = np.flatnonzero(widths == 1)
    receiver = np.flatnonzero(widths == 3)
    if len(donor) != len(receiver):
        raise ValueError("The number of one-bit and three-bit channels must match")
    return widths.astype(np.uint8), donor, receiver


def pack_labels(labels, widths):
    """Pack a [channels, 64] integer label block into 16 bytes per channel."""
    widths, donor, receiver = _partners(widths)
    labels = np.asarray(labels)
    if labels.shape != (len(widths), 64) or labels.dtype.kind not in "iu":
        raise ValueError("Expected integer labels with shape [D, 64]")
    if np.any(labels < 0) or np.any(labels >= (1 << widths[:, None])):
        raise ValueError("Label exceeds the assigned width")
    slots = labels.astype(np.uint8) & 3
    # The receiver's high bit occupies the donor's unused upper bit.
    slots[donor] |= (labels[receiver].astype(np.uint8) >> 1) & 2
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    return np.bitwise_or.reduce(slots.reshape(-1, 16, 4) << shifts, axis=-1)


def unpack_labels(packed, widths):
    """Recover labels using the same deterministic, sorted channel pairing."""
    widths, donor, receiver = _partners(widths)
    packed = np.asarray(packed)
    if packed.shape != (len(widths), 16) or packed.dtype != np.uint8:
        raise ValueError("Expected uint8 data with shape [D, 16]")
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    labels = ((packed[:, :, None] >> shifts) & 3).reshape(-1, 64)
    labels[receiver] |= (labels[donor] & 2) << 1
    labels[donor] &= 1
    return labels
