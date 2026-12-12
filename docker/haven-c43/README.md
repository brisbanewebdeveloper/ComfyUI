# Haven C43 runtime

The Compose service loads the saved Haven C43 workflow's sampler and model patches from this directory. It keeps the existing NVENC format and uses three read-only file mounts for the exact regeneration UNET, fast VAE, and Pika Flex adapter. The other models, curve file, and reference input resolve through the existing ComfyUI directories.

The default `COMFYUI_HAVEN_C43_MODEL_ROOT` points to the retained jobs directory on rtx4090. If the artifacts are stored elsewhere, set this variable to a root with the same relative paths listed in Compose. All three files must already exist.

The residual projection patch targets the current native MiniMax H3 video block. The alias adapter verifies the reviewed Comfy Kitchen CUDA source before enabling the fused path. Recheck the compatibility suite when upgrading the image or GPU driver.

## Verification

`check.py` is the isolated runtime preflight. Use the intended image digest, the read-only model and extension mounts from Compose, and the saved API workflow mounted read-only at `/fixture/workflow.json`. Disable network access and give the isolated container writable scratch directories, including an executable Triton cache for its compiled CUDA extension. The check validates the workflow and artifact headers, runs small CUDA and NVENC fixtures, and leaves its prompt queue empty.
