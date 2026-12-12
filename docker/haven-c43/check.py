"""Validate the C43 runtime in an isolated copy of the current service image."""
import asyncio
import copy
import importlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/app")
import comfy.options

comfy.options.enable_args_parsing()

import torch
from safetensors import safe_open

import execution
import folder_paths
import nodes
from comfy.ops import mixed_precision_ops
from app.assets.manager import default_asset_manager
from comfy.cli_args import args
from comfy.k_diffusion.sampling import sample_euler
from comfy.ldm.minimax.model import DiTBlock, _mod_scale_shift, rope_rotation_table
from comfy_kitchen.backends import cuda
from comfy_extras import nodes_sparse_attention as sparse
from server import PromptServer
from utils.extra_config import load_extra_path_config


WORKFLOW = Path("/fixture/workflow.json")
ARTIFACTS = {
    "diffusion_models": ("unet", "native_h3_regenerate_resolved_int8.safetensors"),
    "vae": ("vae", "fast_h3_vae_noncausal_24l_int8_convrot_trial.safetensors"),
    "loras": ("loras", "pika_h3_flex_ref2va_comfy_bf16.safetensors"),
}


def raises_value_error(operation, message: str) -> None:
    try:
        operation()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(f"Expected ValueError containing {message!r}")


async def check_graph(workflow: dict) -> None:
    valid, error, outputs, node_errors = await execution.validate_prompt("haven-c43-check", copy.deepcopy(workflow), None)
    expected = {node_id for node_id, item in workflow.items()
                if getattr(nodes.NODE_CLASS_MAPPINGS[item["class_type"]], "OUTPUT_NODE", False)}
    assert valid and not node_errors and set(outputs) == expected, (error, node_errors, outputs)
    assert all(node_id in workflow for node_id in ("7", "regen_base", "conditioning"))
    assert "7" in expected
    fixture = copy.deepcopy(workflow)
    validated = {}
    for node_id in fixture:
        valid, reasons, _ = await execution.validate_inputs("haven-c43-all-nodes", fixture, node_id, validated)
        assert valid, (node_id, reasons)

    missing = copy.deepcopy(workflow)
    missing["regen_base"]["inputs"]["unet_name"] = "missing-haven-c43-check.safetensors"
    previous = logging.root.manager.disable
    logging.disable(logging.ERROR)
    try:
        _, _, outputs, node_errors = await execution.validate_prompt("haven-c43-negative", missing, None)
    finally:
        logging.disable(previous)
    assert "7" not in outputs and "regen_base" in node_errors
    assert any(item["type"] == "value_not_in_list" for item in node_errors["regen_base"]["errors"])
    print(f"GRAPH_OK {len(workflow)} nodes, {len(expected)} outputs, invalid UNET rejected", flush=True)


def check_boundary(extension) -> None:
    sampler = importlib.import_module(extension.__name__ + ".sampler")
    sigmas = torch.tensor([0.9, 0.7, 0.5, 0.3, 0.0])
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    options = {"seed": 42}

    def toy_denoiser(value, sigma, **_kwargs):
        return value * 0.625 + sigma.reshape(-1, 1)

    state = {}
    left = sampler.capture_euler_boundary(toy_denoiser, x, sigmas[:3], options, disable=True, state=state)
    right = sampler.resume_exact_boundary(toy_denoiser, left + 1, sigmas[2:], options, disable=True,
                                          state=state, sampler_name="euler")
    expected = sample_euler(toy_denoiser, x, sigmas, extra_args=options, disable=True)
    assert torch.equal(right, expected)
    raises_value_error(
        lambda: sampler.resume_exact_boundary(toy_denoiser, left, sigmas[2:], {"seed": 43},
                                              state=state, sampler_name="euler"), "mismatch")
    raises_value_error(lambda: sampler.HavenPikaExactContinuation.execute(
        state, {"noise_mask": torch.tensor([1.0, 0.0])}, "euler"), "unmasked")
    assert sampler.HavenPikaSeededNoNoise.execute(42)[0].seed == 42
    print("SAMPLER_OK split Euler equals uninterrupted Euler; seed and mask rejection", flush=True)


def check_reference() -> None:
    class Clip:
        def tokenize(self, prompt, *, minimax_ref_items):
            assert prompt == "<Picture 1>"
            assert len(minimax_ref_items) == 1 and minimax_ref_items[0]["type"] == "image"
            return minimax_ref_items[0]["data"]

        def encode_from_tokens_scheduled(self, image):
            return [[image, {}]]

    class Vae:
        def encode(self, image):
            assert image.shape == (1, 32, 32, 3)
            return torch.zeros((1, 24, 1, 2, 2))

    conditioning, latent = nodes.NODE_CLASS_MAPPINGS["MiniMaxH3ReferenceToVideo"].execute(
        Clip(), "<Picture 1>", 32, 32, 5, ref_image_size="match", vae=Vae(),
        ref_images={"ref_image_0": torch.ones((1, 32, 32, 3))})
    assert len(latent["samples"].tensors) == 2
    refs = conditioning[0][1]["minimax_refs"]
    assert len(refs) == 1 and refs[0]["kind"] == "image" and refs[0]["latent_h"] == 2
    print("REFERENCE_OK current reference node preserves tokenizer item and AV payload", flush=True)


def check_projection(extension) -> None:
    torch.manual_seed(42)
    native = cuda.int8_linear
    alias = extension.aliased_projection()
    assert cuda.int8_linear is native and alias is not native
    device, dtype = "cuda", torch.bfloat16
    data = torch.randn((32, 768), device=device, dtype=dtype)
    weight = torch.randint(-32, 32, (768, 768), device=device, dtype=torch.int8)
    scale = torch.full((), 0.01, device=device, dtype=torch.float32)
    residual = torch.randn_like(data)
    gate = torch.randn((768,), device=device, dtype=dtype)
    expected = native(data, weight, scale, out_dtype=dtype, convrot=True,
                      residual=residual, residual_scale=gate)
    destination = residual.clone()
    actual = alias(data, weight, scale, out_dtype=dtype, convrot=True,
                   residual=destination, residual_scale=gate)
    assert actual.data_ptr() == destination.data_ptr() and torch.equal(actual, expected)
    raises_value_error(lambda: alias(data[:8], weight, scale, out_dtype=dtype, convrot=True,
                                    residual=destination[:8], residual_scale=gate), "large-row")

    params = torch.randn((3, 768), device=device, dtype=dtype)
    segs = [(0, 5, 0), (5, 27, 2), (27, 32, 1)]
    actual = extension.mod_scale_shift(data.clone(), params, params * 0.5, segs, _mod_scale_shift)
    expected = _mod_scale_shift(data.clone(), params, params * 0.5, segs)
    assert torch.equal(actual, expected)

    class FixtureAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.out_proj = torch.nn.Identity()

        def forward(self, value, **_kwargs):
            return self.out_proj(value * 0.75)

    attention = FixtureAttention()
    projection = mixed_precision_ops().Linear(768, 768, bias=False, device=device, dtype=dtype)
    projection.load_state_dict({
        "weight": weight,
        "weight_scale": scale,
        "comfy_quant": torch.tensor(list(b'{"format":"int8_tensorwise","convrot":true}'), dtype=torch.uint8),
    })
    attention.out_proj = projection
    residual_module = importlib.import_module(extension.__name__ + ".projection_residual")
    projection.forward = residual_module.projection_forward(projection.forward, projection)
    destination = residual.clone()
    with residual_module.attention_residual(attention, attention, destination, gate[None], [(0, 32, 0)],
                                            FixtureAttention.forward, known_sparse=False) as state:
        actual = attention(data)
    expected = native(data * 0.75, weight, scale, out_dtype=dtype, convrot=True,
                      residual=residual, residual_scale=gate)
    assert state.applied and actual.data_ptr() == destination.data_ptr() and torch.equal(actual, expected)
    with projection.register_forward_hook(lambda *_: None):
        with residual_module.attention_residual(attention, attention, residual.clone(), gate[None], [(0, 32, 0)],
                                                FixtureAttention.forward, known_sparse=False) as state:
            attention(data)
        assert not state.applied

    class Block:
        attn = FixtureAttention()
        mlp = torch.nn.Identity()
        norm1 = norm2 = staticmethod(torch.clone)
        adaln_proj = staticmethod(lambda _: (params, params * 0.5, params) * 2)

    block = Block()
    block.mlp.forward = importlib.import_module(
        nodes.NODE_CLASS_MAPPINGS["HavenH3MLPChunks"].__module__).chunked_forward(block.mlp.forward, 7)
    native_result = DiTBlock.forward(block, data.clone(), None, segs, None)
    haven_result = extension.residual_block_forward(block)(data.clone(), None, segs, None)
    assert torch.equal(native_result, haven_result)
    print("PROJECTION_OK native epilogue bitwise, projection wrapper, hook fallback, modulation, and block math", flush=True)


def check_late_sol(extension) -> None:
    device, dtype = "cuda", torch.bfloat16
    width, tokens = 128, 256
    rng = torch.Generator(device=device).manual_seed(43)
    value = torch.randn((tokens, width), device=device, dtype=dtype, generator=rng)
    # Identity projection keeps the fixture small while running the installed Sol producer.
    attn = SimpleNamespace(heads=1, head_dim=width,
                           q_norm=torch.nn.RMSNorm(width, device=device, dtype=dtype, eps=1e-6),
                           k_norm=torch.nn.RMSNorm(width, device=device, dtype=dtype, eps=1e-6),
                           qkv_proj=lambda x: torch.cat((x, x, x), dim=-1),
                           out_proj=torch.nn.Identity())
    angles = torch.zeros((tokens, width), device=device, dtype=torch.float32)
    rope = rope_rotation_table(angles, dtype)
    options = dict(topk_ratio=None, vsa=False, sigma_start=1.0, sigma_end=0.0,
                   min_tokens=0, dense_blocks=set(), sink_conditioning="off", extra_tokens=0, verbose=False)
    schedule = extension.ScheduledSparsePatch(2.5, 1.9, 0.5, **options)
    attention = extension.HavenSparseAttention(SimpleNamespace(attn=attn), 0, schedule)
    native = sparse.SparseAttnPatch(tau=2.5, **options)
    for sigma, threshold in ((0.8, 2.5), (0.5, 1.9)):
        inputs = {"sigmas": [sigma]}
        assert sparse.h3_eligible(attn, value, rope, inputs, schedule, 0)
        assert schedule.tau == threshold
        native.tau = threshold
        expected = sparse.h3_sparse_attention(attn, value, rope, inputs, native, 0)
        actual = attention(value, rope, inputs)
        assert torch.equal(actual, expected)
    print("SOL_OK loaded producer bitwise against native, including the late threshold", flush=True)


async def main() -> None:
    for config_group in args.extra_model_paths_config:
        for config in config_group:
            load_extra_path_config(config)
    server = PromptServer(asyncio.get_running_loop(), default_asset_manager())
    await nodes.init_extra_nodes(init_api_nodes=False)
    workflow = json.loads(WORKFLOW.read_text())
    await check_graph(workflow)
    for category, (folder, filename) in ARTIFACTS.items():
        model = folder_paths.get_full_path_or_raise(category, filename)
        assert Path(model) == Path("/opt/comfyui/haven-c43/models", folder, filename)
        with safe_open(model, framework="pt") as header:
            assert header.keys()

    extension = importlib.import_module(nodes.NODE_CLASS_MAPPINGS["HavenH3ResidualProjection"].__module__)
    check_boundary(extension)
    check_reference()
    check_projection(extension)
    check_late_sol(extension)
    ffmpeg = os.environ["VHS_FORCE_FFMPEG_PATH"]
    formats = Path("/opt/comfyui/haven-nvenc/formats/h3_nvenc_srgb.json")
    nvenc = json.loads(formats.read_text())["main_pass"]
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=704x1248",
                    "-frames:v", "1", *nvenc, "-f", "null", "-"], check=True)
    assert server.prompt_queue.get_current_queue() == ([], [])
    print("HAVEN_C43_OK artifact headers, NVENC encoder, isolated queue empty", flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    asyncio.run(main())
