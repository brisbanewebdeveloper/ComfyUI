"""Scope native INT8 projection/gate fusion to one known H3 attention call."""
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch.nn.modules import module as module_hooks
import comfy.model_management
import comfy.ops
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout
from .alias_kernel import aliased_projection, uses_native_projection

_NATIVE = comfy.ops.mixed_precision_ops().Linear
_CURRENT = ContextVar('h3_projection_residual', default=None)


def no_hooks(module: torch.nn.Module) -> bool:
    return not any((module._forward_pre_hooks,module._forward_hooks,module._backward_hooks,
                    module._backward_pre_hooks,module_hooks._global_forward_pre_hooks,
                    module_hooks._global_forward_hooks,module_hooks._global_backward_hooks,
                    module_hooks._global_backward_pre_hooks))


def native_method(method: Callable, template: Callable) -> bool:
    actual = getattr(method,'__func__',None)
    return (actual is not None and actual.__code__ is template.__code__
            and actual.__globals__ is comfy.ops.__dict__)


@dataclass
class ProjectionState:
    linear: torch.nn.Module
    residual: torch.Tensor
    gate: torch.Tensor
    segments: list
    applied: bool = False


@contextmanager
def attention_residual(attention: Callable, native_attention: torch.nn.Module,
                       residual: torch.Tensor, gate: torch.Tensor, segments: list,
                       native_forward: Callable, *, known_sparse: bool) -> Iterator[ProjectionState]:
    """Keep attention/global hooks on their original output; always clear scoped state."""
    linear = native_attention.out_proj
    state = ProjectionState(linear,residual,gate,segments)
    known_attention = (attention is native_attention
                       and getattr(attention.forward,'__func__',None) is native_forward)
    eligible = ((known_attention or known_sparse) and no_hooks(native_attention)
                and no_hooks(linear) and not torch.is_grad_enabled()
                and not torch.is_autocast_enabled('cuda') and not torch.compiler.is_compiling()
                and getattr(linear.forward,'_haven_projection_owner',None) is linear
                and not getattr(linear,'comfy_force_forward',False)
                and not getattr(linear,'comfy_force_cast_weights',False)
                and not getattr(linear,'_full_precision_mm',False)
                and not linear.weight_function and not linear.bias_function
                and getattr(linear,'pre_quant_scale',None) is None
                and getattr(linear,'input_scale',None) is None)
    token = _CURRENT.set(state if eligible else None)
    try:
        yield state
    finally:
        _CURRENT.reset(token)


def native_gate(residual: torch.Tensor, projected: torch.Tensor, gate: torch.Tensor,
                segments: list) -> torch.Tensor:
    for start,stop,row in segments:
        residual[start:stop].addcmul_(projected[start:stop],gate[row].to(residual.dtype))
    return residual


def project(linear: torch.nn.Module, value: torch.Tensor, state: ProjectionState) -> torch.Tensor | None:
    """Resolve exactly the native weight-only INT8 context once; gate only after checks."""
    residual,gate,segments = state.residual,state.gate,state.segments
    eligible = (type(value) is torch.Tensor and type(residual) is torch.Tensor
                and value.is_cuda and value.ndim == residual.ndim == 2
                and value.dtype == residual.dtype == torch.bfloat16
                and value.device == residual.device and value.shape[0] == residual.shape[0]
                and value.is_contiguous() and residual.is_contiguous()
                and value.shape[1] % 256 == 0 and residual.shape[1] % 128 == 0
                and type(gate) is torch.Tensor and gate.device == value.device and gate.ndim == 2
                and gate.shape[1] == residual.shape[1] and gate.stride(1) == 1
                and gate.dtype in (torch.bfloat16,torch.float16,torch.float32)
                and value.untyped_storage().data_ptr() != residual.untyped_storage().data_ptr()
                and gate.untyped_storage().data_ptr() != residual.untyped_storage().data_ptr()
                and isinstance(linear.weight,QuantizedTensor)
                and getattr(linear,'quant_format',None) == 'int8_tensorwise'
                and getattr(linear,'layout_type',None) is not None
                and native_method(linear.forward_comfy_cast_weights,_NATIVE.forward_comfy_cast_weights)
                and native_method(linear._forward,_NATIVE._forward)
                and not comfy.model_management.in_training)
    if eligible:
        cursor = 0
        for start,stop,row in segments:
            if (not isinstance(row,int) or not 0 <= row < gate.shape[0] or start != cursor
                    or not 0 <= start <= stop <= value.shape[0]):
                eligible = False
                break
            cursor = stop
        eligible = eligible and cursor == value.shape[0]
    if not eligible:
        return None
    comfy.ops.run_every_op()
    with comfy.ops.CastBiasWeightContext(
            linear,input=None,dtype=linear.weight.dtype,device=value.device,
            bias_dtype=value.dtype,offloadable=True,compute_dtype=value.dtype,
            want_requant=True) as (weight,bias):
        weight = weight.to(dtype=value.dtype)
        supported = (isinstance(weight,QuantizedTensor) and weight.layout_cls is TensorWiseINT8Layout
                     and not weight._params.transposed and weight._params.convrot
                     and weight._params.convrot_groupsize == 256
                     and weight.shape == (residual.shape[1],value.shape[1])
                     and torch.cuda.get_device_capability(value.device) == (8,9))
        if supported:
            qdata,scale = TensorWiseINT8Layout.get_plain_tensors(weight)
            options = dict(x=value,weight=qdata,weight_scale=scale,bias=bias,
                           out_dtype=value.dtype,convrot=True,convrot_groupsize=256,
                           residual=residual,residual_scale=gate[0].to(value.dtype))
            supported = uses_native_projection(options)
        if not supported:
            # Weight patches have already run: preserve the resolved operand and avoid double calls.
            output = torch.nn.functional.linear(value,weight,bias)
            native_gate(residual,output,gate,segments)
            state.applied = True
            return residual
        alias = aliased_projection()
        for start,stop,row in segments:
            count = stop-start
            if not count:
                continue
            activation,target = value[start:stop],residual[start:stop]
            # Match the large-row quantizer/GEMM route for tiny text/tag segments.
            if count < 16:
                padded = value.new_zeros((16,value.shape[1]))
                padded[:count].copy_(activation)
                buffer = residual.new_zeros((16,residual.shape[1]))
                buffer[:count].copy_(target)
                activation,destination = padded,buffer
            else:
                destination = target
            output = alias(activation, qdata, scale, bias, value.dtype, True, 256,
                           residual=destination, residual_scale=gate[row].to(value.dtype))
            if output.data_ptr() != destination.data_ptr():
                raise RuntimeError('Aliased projection returned a new output;do not continue mutated state')
            if count < 16:
                target.copy_(output[:count])
        state.applied = True
        return residual


def projection_forward(original: Callable, owner: torch.nn.Module) -> Callable:
    """Retain arbitrary custom/bypass forwards; patch only a known native linear."""
    known = native_method(original,_NATIVE.forward)
    def forward(value: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        state = _CURRENT.get()
        if known and not args and not kwargs and state is not None and state.linear is owner:
            result = project(owner,value,state)
            if result is not None:
                return result
        return original(value,*args,**kwargs)
    forward._haven_projection_owner = owner if known else None
    return forward
