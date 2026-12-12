"""Experimental MiniMax H3 MLP chunking that retains existing layer forwards."""
import logging
from collections.abc import Callable

import torch
import comfy_kitchen as ck
from comfy.ldm.minimax.model import MLP
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import ComfyExtension, io


def chunked_forward(original: Callable[[torch.Tensor], torch.Tensor],
                    rows: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bound activation rows while preserving the original MLP and adapter calls."""
    if rows < 1:
        raise ValueError('chunk_rows must be positive')

    def forward(x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-2] <= rows:
            return original(x)
        return torch.cat([original(part) for part in x.split(rows, dim=-2)], dim=-2)

    forward._haven_chunk_rows = rows
    return forward


class HavenH3MLPChunks(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id='HavenH3MLPChunks', display_name='H3 MLP Token Chunks (Experimental)',
                         category='experimental/model/patches', is_experimental=True,
                         description='Reduce MLP activation memory while calling existing MiniMax H3 forwards, including bypass LoRAs.',
                         inputs=[io.Model.Input('model'), io.Int.Input('chunk_rows', default=4096,
                                 min=1, max=2147483647, step=256)], outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model: ModelPatcher, chunk_rows: int) -> io.NodeOutput:
        patched = model.clone()
        count = 0
        for name, module in model.get_model_object('diffusion_model').named_modules():
            if isinstance(module, MLP):
                key = f'diffusion_model.{name}.forward'
                patched.add_object_patch(key, chunked_forward(model.get_model_object(key), chunk_rows))
                count += 1
        if not count:
            raise ValueError('No native MiniMax H3 MLP modules found')
        logging.info('H3 MLP token chunks: %d modules, %d rows; existing forwards retained', count, chunk_rows)
        return io.NodeOutput(patched)


def triton_sample(executor: Callable, *args, **kwargs):
    """Scope installed Triton dispatch to this sample and restore backend policy."""
    enabled = ck.registry.is_available('triton')
    ck.registry.enable('triton')
    try:
        with ck.registry.use_backend('triton'):
            return executor(*args, **kwargs)
    finally:
        if not enabled:
            ck.registry.disable('triton')


class HavenH3TritonBackend(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id='HavenH3TritonBackend',
                         display_name='H3 Installed Triton Backend (Experimental)',
                         category='experimental/model/patches', is_experimental=True,
                         description='Use installed Comfy Kitchen Triton kernels during sampling; retain original layer forwards and LoRA adapters.',
                         inputs=[io.Model.Input('model')], outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model: ModelPatcher) -> io.NodeOutput:
        patched = model.clone()
        patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, 'haven_h3_triton', triton_sample)
        return io.NodeOutput(patched)


class H3MLPChunksExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [HavenH3MLPChunks, HavenH3TritonBackend]


async def comfy_entrypoint() -> H3MLPChunksExtension:
    return H3MLPChunksExtension()
