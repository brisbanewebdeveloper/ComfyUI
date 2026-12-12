"""Apply native gated residuals immediately after each existing MLP tile."""
from collections.abc import Callable

import torch

from .projection_residual import no_hooks


def stream_mlp_gate(mlp: torch.nn.Module, h: torch.Tensor, x: torch.Tensor,
                    gate: torch.Tensor, segments: list, native_gate: Callable) -> torch.Tensor:
    """Retain projection tiles and adapters; fall back for hooks or aliasing."""
    rows = getattr(mlp.forward, '_haven_chunk_rows', None)
    eligible = (isinstance(rows, int) and rows > 0 and not torch.is_grad_enabled()
                and h.ndim == 2 and h.shape == x.shape and h.device == x.device
                and h.dtype == x.dtype and h.shape[0] > rows
                and h.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
                and gate.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
                and no_hooks(mlp))
    if eligible:
        eligible = all(0 <= a <= b <= h.shape[0] and
                       (isinstance(row, int) or
                        (isinstance(row, torch.Tensor) and row.ndim == 1 and row.shape[0] == b - a))
                       for a, b, row in segments)
    if not eligible:
        return native_gate(x, gate, mlp(h), segments)
    for start in range(0, h.shape[0], rows):
        stop = min(start+rows, h.shape[0])
        tile = mlp(h[start:stop])
        for a, b, row in segments:
            low, high = max(start, a), min(stop, b)
            if low >= high:
                continue
            selected = row if isinstance(row, int) else row[low-a:high-a]
            weight = gate[selected].to(x.dtype)
            x[low:high].addcmul_(tile[low-start:high-start], weight)
        del tile
    return x
