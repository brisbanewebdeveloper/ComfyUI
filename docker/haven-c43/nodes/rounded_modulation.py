"""Scale and shift fusion retaining native low-precision rounding."""
from collections.abc import Callable

import torch
import triton
import triton.language as tl

@triton.jit(do_not_specialize=['SIZE', 'START', 'ROW'])
def _scale_shift(H, Shift, Scale, SIZE, WIDTH: tl.constexpr, START, ROW,
                 SHIFT_STRIDE: tl.constexpr, SCALE_STRIDE: tl.constexpr,
                 BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < SIZE
    column = index % WIDTH
    dtype = H.dtype.element_ty
    value = tl.load(H + START * WIDTH + index, valid, other=0).to(tl.float32)
    scale = tl.load(Scale + ROW * SCALE_STRIDE + column, valid, other=0).to(dtype)
    shift = tl.load(Shift + ROW * SHIFT_STRIDE + column, valid, other=0).to(dtype)
    # Native: cast scale, round(1+scale), round(h*factor), then round(+shift).
    factor = (1.0 + scale.to(tl.float32)).to(dtype)
    multiplied = (value * factor.to(tl.float32)).to(dtype)
    output = (multiplied.to(tl.float32) + shift.to(tl.float32)).to(dtype)
    tl.store(H + START * WIDTH + index, output, valid)


def mod_scale_shift(h: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor,
                    segments: list, fallback: Callable) -> torch.Tensor:
    """Fuse eligible scalar-row segments; preserve native behavior elsewhere."""
    eligible = (not torch.is_grad_enabled() and h.is_cuda and h.ndim == 2
                and h.dtype in (torch.float16, torch.bfloat16) and h.is_contiguous()
                and all(v.device == h.device and v.ndim == 2
                        and v.dtype in (torch.float16, torch.bfloat16, torch.float32)
                        and v.shape[1] == h.shape[1] and v.stride(1) == 1
                        for v in (shift, scale)))
    if eligible:
        eligible = all(isinstance(row, int) and 0 <= row < min(shift.shape[0], scale.shape[0])
                       and 0 <= start <= stop <= h.shape[0] for start, stop, row in segments)
    if not eligible:
        return fallback(h, shift, scale, segments)
    width = h.shape[1]
    for start, stop, row in segments:
        count = (stop-start) * width
        if count:
            _scale_shift[(triton.cdiv(count, 1024),)](
                h, shift, scale, count, width, start, row, shift.stride(0), scale.stride(0),
                BLOCK=1024, enable_fp_fusion=False)
    return h
