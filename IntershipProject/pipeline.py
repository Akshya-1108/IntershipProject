"""Task 6: End-to-end text-to-image generation pipeline.

This module integrates all five preceding tasks into a single callable
interface with two interchangeable backends:

    Backend "gan"
    -------------
    Task 4  ->  CLIP tokeniser + text encoder  (tokenization.py)
    Task 5  ->  Attention-enhanced GAN          (attention_gan.py)
    Fast path; produces 64x64 images in seconds; useful for prototyping.

    Backend "sd"
    ------------
    Task 4  ->  CLIP tokeniser + text encoder  (inside Stable Diffusion)
    Task 1  ->  LoRA fine-tuned UNet           (fine_tune_lora.py weights)
    High-quality path; produces 512x512 images; requires a GPU.

Pipeline design decisions
--------------------------
- Both backends expose the same generate(prompt, backend, **kwargs) API so
  the Gradio UI (app.py) and CLI callers are backend-agnostic.
- LoRA weights are loaded at inference time with pipe.load_lora_weights(),
  which merges the LoRA delta into the frozen UNet without keeping two copies
  of the full model in memory.
- If the LoRA directory does not exist (e.g., Task 1 was not run yet), the
  pipeline falls back gracefully to the base SD model.
- attention_slicing() is enabled for the SD pipeline on CUDA to reduce VRAM
  usage during the multi-step denoising loop.

CLI usage
---------
    python pipeline.py --prompt "a tiger lily in bloom" --backend sd
    python pipeline.py --prompt "a pink primrose"       --backend gan
"""

import argparse
import os

import torch
from PIL import Image

from tokenization import encode

OUT_DIR = "./Outputs/pipeline"
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Backend: Attention-GAN (Task 5)
# ---------------------------------------------------------------------------

def run_gan(
    prompt: str,
    weights: str | None = None,
    latent_dim: int = 128,
    img_size: int = 64,
) -> Image.Image:
    """Run the attention-enhanced GAN (Task 5) for fast inference.

    Parameters
    ----------
    prompt     : natural-language description of the desired image
    weights    : path to saved attn_generator.pth (from train() in attention_gan.py)
    latent_dim : must match the value used during training
    img_size   : spatial resolution of the output (must match training config)

    Returns
    -------
    PIL.Image  : generated image at img_size x img_size resolution
    """
    from attention_gan import AttnGenerator
    from transformers import CLIPTokenizer, CLIPTextModel

    # Step 1 (Task 4): Encode the prompt into CLIP embeddings
    tokenizer    = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
    _, text_emb  = encode([prompt], tokenizer, text_encoder)

    # Step 2 (Task 5): Load the attention-GAN generator
    G = AttnGenerator(latent_dim, text_encoder.config.hidden_size, img_size).to(DEVICE).eval()
    if weights and os.path.exists(weights):
        G.load_state_dict(torch.load(weights, map_location=DEVICE))
        print(f"Loaded Attn-GAN weights from {weights}")
    else:
        print("No Attn-GAN weights found — using random init (demo only).")

    # Step 3: Forward pass — sample noise and generate an image
    with torch.no_grad():
        z   = torch.randn(1, latent_dim, device=DEVICE)
        img = G(z, text_emb)[0]

    # Convert from [-1,1] tensor to uint8 PIL image
    img = (img.clamp(-1, 1) + 1) / 2
    arr = (img.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    return Image.fromarray(arr)


# ---------------------------------------------------------------------------
# Backend: Stable Diffusion + LoRA (Task 1)
# ---------------------------------------------------------------------------

def run_sd(
    prompt: str,
    lora_dir: str | None = None,
    steps: int = 25,
    guidance: float = 7.5,
) -> Image.Image:
    """Run Stable Diffusion v1.5, optionally with LoRA weights from Task 1.

    Parameters
    ----------
    prompt    : natural-language description of the desired image
    lora_dir  : directory containing adapter_model.bin saved by fine_tune_lora.py
    steps     : number of DDIM denoising steps (more steps = higher quality)
    guidance  : classifier-free guidance scale (higher = more prompt-faithful)

    Returns
    -------
    PIL.Image : 512x512 generated image
    """
    from diffusers import StableDiffusionPipeline

    dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
    pipe  = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=dtype,
        safety_checker=None,
    ).to(DEVICE)

    # Merge LoRA fine-tune weights if available (Task 1 output)
    if lora_dir and os.path.isdir(lora_dir):
        try:
            pipe.load_lora_weights(lora_dir)
            print(f"Loaded LoRA weights from {lora_dir}")
        except Exception as exc:
            print(f"Could not load LoRA weights ({exc}); using base SD model.")

    # Reduces peak VRAM usage by processing attention heads sequentially
    if DEVICE.type == "cuda":
        pipe.enable_attention_slicing()

    return pipe(prompt, num_inference_steps=steps, guidance_scale=guidance).images[0]


# ---------------------------------------------------------------------------
# Unified generate() interface
# ---------------------------------------------------------------------------

def generate(prompt: str, backend: str = "sd", **kwargs) -> Image.Image:
    """Generate an image from a text prompt using the specified backend.

    Parameters
    ----------
    prompt  : text description of the target image
    backend : "sd" for Stable Diffusion + LoRA, "gan" for Attention-GAN
    **kwargs: forwarded to run_sd() or run_gan() (e.g., steps, guidance, weights)
    """
    if backend == "gan":
        return run_gan(prompt, **kwargs)
    if backend == "sd":
        return run_sd(prompt, **kwargs)
    raise ValueError(f"Unknown backend: {backend!r}  (choose 'sd' or 'gan')")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Task 6: Text-to-image pipeline (GAN or Stable Diffusion)"
    )
    parser.add_argument("--prompt",      required=True,
                        help="Text description of the image to generate")
    parser.add_argument("--backend",     choices=["sd", "gan"], default="sd",
                        help="Generation backend (default: sd)")
    parser.add_argument("--lora",        default="./Outputs/lora",
                        help="Directory of LoRA weights for the SD backend")
    parser.add_argument("--gan-weights", default="./Outputs/attn_gan/attn_generator.pth",
                        help="Path to saved AttnGenerator weights for the GAN backend")
    parser.add_argument("--out",         default=None,
                        help="Output file path (default: Outputs/pipeline/<backend>_output.png)")
    args = parser.parse_args()

    if args.backend == "sd":
        img = run_sd(args.prompt, lora_dir=args.lora)
    else:
        img = run_gan(args.prompt, weights=args.gan_weights)

    out_path = args.out or os.path.join(OUT_DIR, f"{args.backend}_output.png")
    img.save(out_path)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
