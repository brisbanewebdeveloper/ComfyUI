"""Exact MiniMax H3 continuation across the draft sampler split."""
from functools import partial

import torch

from comfy.k_diffusion.sampling import default_noise_sampler, sample_euler, sample_lcm
from comfy.samplers import KSAMPLER
from comfy_api.latest import io
from comfy_extras.nodes_custom_sampler import Noise_EmptyNoise


SplitState = io.Custom("PIKA_SPLIT_STATE")
CATEGORY = "sampling/custom_sampling/haven"


def public_seed(extra_args: dict | None) -> int:
    seed = (extra_args or {}).get("seed")
    if not isinstance(seed, int) or not 0 <= seed < 2**64 - 1:
        raise ValueError("Haven continuation requires an explicit valid public seed")
    return seed


def capture_euler_boundary(model, x, sigmas, extra_args=None, callback=None, disable=None, *, state):
    seed = public_seed(extra_args)
    if sigmas.ndim != 1 or len(sigmas) < 2 or not 0 < float(sigmas[-1]) < 1:
        raise ValueError("Boundary capture requires a nonterminal sigma strictly between 0 and 1")
    result = sample_euler(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)
    # Save the raw state before KSAMPLER applies inverse scaling at the split.
    state.update(raw=result.detach().to(device="cpu", copy=True), seed=seed,
                 sigma=float(sigmas[-1]), device=result.device)
    return result


def resume_exact_boundary(model, x, sigmas, extra_args=None, callback=None, disable=None,
                          *, state, sampler_name):
    raw = state.get("raw")
    if raw is None:
        raise ValueError("The preceding sampler has not captured its boundary")
    if (raw.shape != x.shape or raw.dtype != x.dtype or state["device"] != x.device
            or state["seed"] != public_seed(extra_args) or state["sigma"] != float(sigmas[0])):
        raise ValueError("Continuation boundary shape, dtype, device, seed, or sigma mismatch")
    restored = raw.to(device=x.device)
    options = dict(extra_args=extra_args, callback=callback, disable=disable)
    if sampler_name == "euler":
        return sample_euler(model, restored, sigmas, **options)
    if sampler_name == "lcm":
        # The captured Euler head makes no noise draws from LCM's local generator.
        noise_sampler = default_noise_sampler(restored, seed=state["seed"])
        return sample_lcm(model, restored, sigmas, noise_sampler=noise_sampler, **options)
    raise ValueError("Exact continuation supports only installed LCM or Euler")


class HavenPikaCaptureEuler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="HavenPikaCaptureEuler", category=CATEGORY,
                         outputs=[io.Sampler.Output(), SplitState.Output()])

    @classmethod
    def fingerprint_inputs(cls) -> float:
        return float("nan")

    @classmethod
    def execute(cls) -> io.NodeOutput:
        state = {}
        sampler = KSAMPLER(partial(capture_euler_boundary, state=state))
        return io.NodeOutput(sampler, state)


class HavenPikaSeededNoNoise(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="HavenPikaSeededNoNoise", category=CATEGORY,
                         inputs=[io.Int.Input("noise_seed", default=42, min=0, max=2**64 - 2)],
                         outputs=[io.Noise.Output()])

    @classmethod
    def execute(cls, noise_seed: int) -> io.NodeOutput:
        noise = Noise_EmptyNoise()
        noise.seed = public_seed({"seed": noise_seed})
        return io.NodeOutput(noise)


class HavenPikaExactContinuation(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(node_id="HavenPikaExactContinuation", category=CATEGORY,
                         inputs=[SplitState.Input("state"), io.Latent.Input("latent"),
                                 io.Combo.Input("sampler_name", options=["lcm", "euler"])],
                         outputs=[io.Sampler.Output()])

    @classmethod
    def execute(cls, state: dict, latent: dict, sampler_name: str) -> io.NodeOutput:
        mask = latent.get("noise_mask")
        if mask is not None:
            parts = mask.unbind() if mask.is_nested else (mask,)
            if not all(bool((part == 1).all()) for part in parts):
                raise ValueError("Exact continuation requires an unmasked trajectory")
        sampler = KSAMPLER(partial(resume_exact_boundary, state=state, sampler_name=sampler_name))
        return io.NodeOutput(sampler)
