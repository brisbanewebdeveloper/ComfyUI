"""Haven's reviewed CUDA residual epilogue with aliased output."""
import hashlib
import inspect
from functools import cache

import comfy_kitchen as ck
import comfy_kitchen.backends.cuda as backend

NATIVE_SOURCE_SHA256 = "b15aa78fa6b38ea312de7f6e9edab5e627e52509520128bc4e21790543dfc1a4"


def uses_native_projection(options: dict) -> bool:
    return ck.registry.get_implementation("int8_linear", kwargs=options) is backend.int8_linear


@cache
def aliased_projection():
    """Build the private callable only for the exact reviewed backend revision."""
    source = inspect.getsource(backend.int8_linear)
    if hashlib.sha256(source.encode()).hexdigest() != NATIVE_SOURCE_SHA256:
        raise RuntimeError("Haven C43 requires the reviewed Comfy Kitchen CUDA INT8 kernel")
    allocation = '    out = torch.empty((m, n), dtype=out_dtype, device=x.device)'
    before, after = source.rsplit(allocation, 1)
    modified = before + '''    if (m < 16 or residual is None or residual.shape != (m,n)
            or not residual.is_contiguous() or residual.dtype != out_dtype
            or residual_scale is None or residual_scale.numel() != n
            or residual_scale.dtype != out_dtype):
        raise ValueError('Alias probe requires contiguous large-row residual and channel scale')
    out = residual''' + after
    marker = '\n    if not used_cutlass:\n'
    modified = modified.replace(marker, '''
    if not fused_residual_done:
        raise RuntimeError('Alias probe requires supported CUTLASS residual epilogue')
''' + marker)
    inner = '\n        if not used_cutlass:\n'
    modified = modified.replace(inner, "\n        if not fused_residual_done:\n            raise RuntimeError('Alias probe rejects unfused CUTLASS fallback')\n" + inner)
    namespace = dict(vars(backend))
    exec(compile(modified, '<haven-c43-aliased-int8-linear>', 'exec'), namespace)
    return namespace['int8_linear']
