"""
RunPod Serverless handler for Z-Image (Tongyi-MAI/Z-Image).

Accepts:
  - prompt (str): Text description of the image to generate
  - negative_prompt (str, optional): What to avoid in the image
  - width (int, optional): Output width, default 1024
  - height (int, optional): Output height, default 1024
  - num_inference_steps (int, optional): Diffusion steps, default 50
  - guidance_scale (float, optional): CFG scale, default 4.0
  - seed (int, optional): Random seed for reproducibility

Returns:
  - image (str): Base64-encoded PNG
  - width (int): Output width
  - height (int): Output height
  - seed (int): Seed used
"""

import base64
import io
import os

import torch

import runpod

# ---------------------------------------------------------------------------
# Model loading (runs once on cold start)
# ---------------------------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16

MODEL_ID = "Tongyi-MAI/Z-Image"

# Use RunPod volume cache if available
CACHE_DIR = "/runpod-volume/huggingface-cache/hub"
if os.path.exists(CACHE_DIR):
    os.environ["HF_HOME"] = "/runpod-volume/huggingface-cache"
    print(f"[z-image] Using RunPod model cache at {CACHE_DIR}")

print(f"[z-image] Loading model on {DEVICE} with {DTYPE}...")

from diffusers import ZImagePipeline

pipe = ZImagePipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=DTYPE,
)
pipe.to(DEVICE)

# Enable memory optimizations
pipe.enable_model_cpu_offload()

print("[z-image] Model loaded and ready.")

# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

def handler(job):
    inp = job["input"]

    prompt = inp.get("prompt")
    if not prompt:
        return {"error": "Missing required field: prompt"}

    negative_prompt = inp.get("negative_prompt", "")
    width = inp.get("width", 1024)
    height = inp.get("height", 1024)
    num_inference_steps = inp.get("num_inference_steps", 50)
    guidance_scale = inp.get("guidance_scale", 4.0)
    seed = inp.get("seed", -1)

    # Clamp dimensions to supported range
    width = max(512, min(2048, width))
    height = max(512, min(2048, height))

    # Ensure dimensions are divisible by 8
    width = (width // 8) * 8
    height = (height // 8) * 8

    try:
        # Set up generator for reproducibility
        if seed == -1:
            generator = torch.Generator(DEVICE)
            seed = generator.seed()
        else:
            generator = torch.Generator(DEVICE).manual_seed(seed)

        print(f"[z-image] Generating {width}x{height}, steps={num_inference_steps}, cfg={guidance_scale}, seed={seed}")
        print(f"[z-image] Prompt: \"{prompt[:100]}...\"")

        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            cfg_normalization=False,
            generator=generator,
        ).images[0]

        # Encode to PNG base64
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

        print(f"[z-image] Generated {len(buf.getvalue()) / 1024:.1f}KB PNG")

        return {
            "image": image_b64,
            "width": width,
            "height": height,
            "seed": seed,
        }

    except Exception as e:
        return {"error": str(e)}


runpod.serverless.start({"handler": handler})
