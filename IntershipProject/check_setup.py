"""Environment verification script.

Run this before executing any task script to confirm that the required
libraries are installed and a GPU is available (or that CPU fallback is
acceptable for your intended task).

Usage:
    python check_setup.py
"""

import torch
import transformers
from diffusers import StableDiffusionPipeline  # noqa: F401 — import verifies install

print(f"PyTorch version    : {torch.__version__}")
print(f"GPU available      : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU name           : {torch.cuda.get_device_name(0)}")
    print(f"VRAM (total)       : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"Transformers version: {transformers.__version__}")
print("\nSetup verification complete.")
