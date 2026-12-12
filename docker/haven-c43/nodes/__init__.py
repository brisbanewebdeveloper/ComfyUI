"""Compatibility nodes used by the saved Haven C43 workflow."""
import math
from functools import wraps

import folder_paths
import nodes
from comfy.ldm.minimax.model import Attention, DiTBlock, MiniMaxH3Model, _mod_gate, _mod_scale_shift
from comfy.model_management import cast_to
from comfy.model_patcher import ModelPatcher
from comfy.patcher_extension import CallbacksMP
from comfy_api.latest import ComfyExtension, io
from comfy_extras import nodes_sparse_attention as sparse

from .alias_kernel import aliased_projection
from .projection_residual import attention_residual, projection_forward
from .rounded_modulation import mod_scale_shift
from .sampler import HavenPikaCaptureEuler, HavenPikaExactContinuation, HavenPikaSeededNoNoise
from .streaming_mlp import stream_mlp_gate


MODEL_CATEGORY = "experimental/model/patches"
PRODUCER_ROWS = 32768


class HavenH3SharpCurvesOnly(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="HavenH3SharpCurvesOnly", category=MODEL_CATEGORY,
                         inputs=[io.Model.Input("model"),
                                 io.Combo.Input("curve_name", options=folder_paths.get_filename_list("loras")),
                                 io.Combo.Input("curve_table", options=folder_paths.get_filename_list("diffusion_models")),
                                 io.Float.Input("curve_strength", default=1.0, min=-2.0, max=2.0, step=0.01)],
                         outputs=[io.Model.Output(), io.String.Output()])

    @classmethod
    def execute(cls, model: ModelPatcher, curve_name: str, curve_table: str,
                curve_strength: float) -> io.NodeOutput:
        patched = model.clone()
        regen = nodes.NODE_CLASS_MAPPINGS["OpenH3RegenLora"]
        report = regen._apply_curves(patched, curve_name, curve_table, curve_strength)
        return io.NodeOutput(patched, report)


class HavenH3BenchmarkLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="HavenH3BenchmarkLatent", category="experimental/benchmark",
                         inputs=[io.Latent.Input("latent")], outputs=[io.Latent.Output()])

    @classmethod
    def fingerprint_inputs(cls, **kwargs) -> float:
        return float("nan")

    @classmethod
    def execute(cls, latent: dict) -> io.NodeOutput:
        return io.NodeOutput(latent)


class ScheduledSparsePatch(sparse.SparseAttnPatch):
    def __init__(self, early_tau: float, late_tau: float, cutoff: float, **options) -> None:
        if not (0 <= late_tau <= early_tau <= 4 and 0 < cutoff < 1):
            raise ValueError("Require a denser late threshold and a cutoff between 0 and 1")
        super().__init__(tau=early_tau, **options)
        self.early_tau = early_tau
        self.late_tau = late_tau
        self.cutoff = cutoff

    def dense_reason(self, transformer_options: dict, tokens: int, block_index: int | None):
        sigmas = transformer_options.get("sigmas")
        if sigmas is not None:
            sigma = float(sigmas[0])
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError("Sigma must be finite and non-negative")
            self.tau = self.late_tau if sigma <= self.cutoff else self.early_tau
        return super().dense_reason(transformer_options, tokens, block_index)


class HavenSparseAttention:
    """The C43 Sol producer, retaining its qualified projection batch size."""

    def __init__(self, block: DiTBlock, index: int, patch: ScheduledSparsePatch) -> None:
        self.block = block
        self.index = index
        self.patch = patch

    def __call__(self, h, rope_freqs=None, transformer_options=None):
        attn = self.block.attn
        tokens = h.shape[0]
        qw = cast_to(attn.q_norm.weight, device=h.device)
        kw = cast_to(attn.k_norm.weight, device=h.device)
        key = (self.index, tokens, tuple(transformer_options.get("uuids", ())))
        sink, sink_q = self.patch.sinks(transformer_options, tokens)

        def chunks():
            for part in h.split(PRODUCER_ROWS, dim=0):
                yield attn.qkv_proj(part)

        out = self.patch.sol_attn_chunked(key, chunks, tokens, attn.heads, rope_freqs, (qw, kw),
                                          sink_blocks=list(sink), sink_q=list(sink_q),
                                          rope_eps=attn.q_norm.eps)
        return attn.out_proj(out.view(tokens, attn.heads * attn.head_dim))

    def replace_block(self, args: dict, extra: dict) -> dict:
        if sparse.h3_eligible(self.block.attn, args["img"], args["rope_freqs"],
                              args["transformer_options"], self.patch, self.index):
            args = {**args, "attention": self}
        return extra["original_block"](args)


class HavenH3LateSol(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="HavenH3LateSol", category=MODEL_CATEGORY,
                         inputs=[io.Model.Input("model"),
                                 io.Float.Input("early_tau", default=2.5, min=0, max=4, step=0.05),
                                 io.Float.Input("late_tau", default=1.9, min=0, max=4, step=0.05),
                                 io.Float.Input("cutoff", default=0.5, min=0.01, max=0.99, step=0.01),
                                 io.String.Input("dense_blocks", default="0,1,48,49"),
                                 io.Int.Input("min_tokens", default=12288, min=0, max=1048576),
                                 io.Int.Input("extra_tokens", default=256, min=0, max=256),
                                 io.Combo.Input("sink_conditioning", options=["exact_kv_and_rows", "exact_kv", "off"],
                                                default="exact_kv_and_rows")],
                         outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model: ModelPatcher, early_tau: float, late_tau: float, cutoff: float,
                dense_blocks: str, min_tokens: int, extra_tokens: int,
                sink_conditioning: str) -> io.NodeOutput:
        diffusion = model.get_model_object("diffusion_model")
        if type(diffusion) is not MiniMaxH3Model:
            raise ValueError("Haven Late Sol requires native MiniMax H3 video")
        sampling = model.get_model_object("model_sampling")
        patch = ScheduledSparsePatch(
            early_tau, late_tau, cutoff, topk_ratio=None, vsa=False,
            sigma_start=float(sampling.percent_to_sigma(0)),
            sigma_end=float(sampling.percent_to_sigma(1)), min_tokens=min_tokens,
            dense_blocks=sparse.parse_block_list(dense_blocks), sink_conditioning=sink_conditioning,
            extra_tokens=extra_tokens, verbose=False)
        patched = model.clone()
        sparse.install_override(patch, patched.model_options["transformer_options"])
        patched.add_callback_with_key(
            CallbacksMP.ON_PREPARE_STATE, "block_sparse_attention",
            lambda _model, _timestep, options: sparse.install_override(patch, options["transformer_options"]))
        patched.add_callback_with_key(CallbacksMP.ON_CLEANUP, "block_sparse_attention", lambda _model: patch.reset())
        for index, block in enumerate(diffusion.blocks):
            attention = HavenSparseAttention(block, index, patch)
            patched.set_model_patch_replace(attention.replace_block, "dit", "double_block", index)
        return io.NodeOutput(patched)


def residual_block_forward(block: DiTBlock):
    """Install the Haven epilogue at the current H3 block's gated residual boundary."""
    @wraps(DiTBlock.forward)
    def forward(x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        attention = block.attn if attention is None else attention
        known_sparse = isinstance(attention, HavenSparseAttention) and attention.block is block
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(t_emb)
        h = mod_scale_shift(block.norm1(x), shift_msa, scale_msa, mod_segments, _mod_scale_shift)
        with attention_residual(attention, block.attn, x, gate_msa, mod_segments,
                                Attention.forward, known_sparse=known_sparse) as state:
            out = attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options)
        x = out if state.applied else _mod_gate(x, gate_msa, out, mod_segments)
        h = mod_scale_shift(block.norm2(x), shift_mlp, scale_mlp, mod_segments, _mod_scale_shift)
        return stream_mlp_gate(block.mlp, h, x, gate_mlp, mod_segments, _mod_gate)

    return forward


class HavenH3ResidualProjection(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="HavenH3ResidualProjection", category=MODEL_CATEGORY,
                         inputs=[io.Model.Input("model")], outputs=[io.Model.Output()])

    @classmethod
    def execute(cls, model: ModelPatcher) -> io.NodeOutput:
        diffusion = model.get_model_object("diffusion_model")
        if type(diffusion) is not MiniMaxH3Model or len(diffusion.blocks) != 50:
            raise ValueError("Haven residual projection requires native 50-block MiniMax H3 video")
        aliased_projection()
        patched = model.clone()
        for index, block in enumerate(diffusion.blocks):
            path = f"diffusion_model.blocks.{index}"
            original_block = model.get_model_object(f"{path}.forward")
            if getattr(original_block, "__func__", None) is not DiTBlock.forward:
                raise ValueError(f"Haven residual projection requires the native block forward at index {index}")
            path_projection = f"{path}.attn.out_proj.forward"
            original_projection = model.get_model_object(path_projection)
            patched.add_object_patch(path_projection, projection_forward(original_projection, block.attn.out_proj))
            patched.add_object_patch(f"{path}.forward", residual_block_forward(block))
        return io.NodeOutput(patched)


class HavenC43Extension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [HavenPikaCaptureEuler, HavenPikaExactContinuation, HavenPikaSeededNoNoise,
                HavenH3SharpCurvesOnly, HavenH3BenchmarkLatent, HavenH3LateSol, HavenH3ResidualProjection]


async def comfy_entrypoint() -> HavenC43Extension:
    return HavenC43Extension()
