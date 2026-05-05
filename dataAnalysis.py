"""Task 3: Load, inspect, and visualise the Oxford Flowers-102 dataset.

Dataset overview
----------------
Oxford Flowers-102 is a public benchmark (Nilsback & Zisserman, 2008) that
contains 8,189 images across 102 flower categories.  It is widely used for
fine-grained visual recognition and conditional image generation tasks.

Preprocessing applied here
---------------------------
1. Resize to 128x128  — standardises resolution so every image feeds into
   downstream GAN/diffusion models with the same tensor shape.
2. ToTensor           — converts PIL uint8 (0-255) to float32 (0.0-1.0).
3. Normalize([0.5],[0.5]) — shifts pixel range to [-1, 1], which matches the
   Tanh output of the CGAN generator and the convention used by most GAN
   training loops (real and fake images live in the same [-1,1] space).

Outputs
-------
- Console: total image count, class count, average images per class
- File   : Outputs/task3_evidence.png  — three sample images with class labels
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision import datasets, transforms

# Use uppercase 'Outputs' to stay consistent with every other task script.
OUT_DIR = "./Outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# --- Preprocessing pipeline ---------------------------------------------------
# Images are resized and normalised so they can feed directly into the CGAN
# and attention-GAN models defined in the other task scripts.
transform = transforms.Compose([
    transforms.Resize((128, 128)),          # fixed spatial resolution
    transforms.ToTensor(),                  # uint8 -> float32 [0, 1]
    transforms.Normalize([0.5, 0.5, 0.5],  # per-channel shift to [-1, 1]
                         [0.5, 0.5, 0.5]),
])

print("Loading Oxford Flowers-102 (train split)...")
print("  Source: torchvision.datasets.Flowers102  (auto-downloads to ./Data)")

try:
    # 'download=True' fetches the dataset from the Oxford website on first run.
    # Subsequent runs reuse the cached copy under ./Data.
    dataset = datasets.Flowers102(
        root="./Data", split="train", download=True, transform=transform
    )

    # --- Dataset statistics ---------------------------------------------------
    labels = [label for _, label in dataset]
    unique_classes, counts = np.unique(labels, return_counts=True)

    print("\n--- Dataset Statistics ---")
    print(f"  Total images      : {len(dataset)}")
    print(f"  Image resolution  : 128 x 128 pixels, 3 channels (RGB)")
    print(f"  Number of classes : {len(unique_classes)}")
    print(f"  Avg images/class  : {np.mean(counts):.2f}")
    print(f"  Min images/class  : {counts.min()}")
    print(f"  Max images/class  : {counts.max()}")

    # --- Visualisation --------------------------------------------------------
    # Unnormalise (reverse the [-1,1] normalisation) before passing to imshow
    # so the colours display correctly in the saved PNG.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle("Oxford Flowers-102 — Sample Images (Task 3)", fontsize=13)

    for i in range(3):
        img, label = dataset[i]
        # Reverse normalisation: x_display = x_normalised / 2 + 0.5  -> [0, 1]
        img_display = img / 2 + 0.5
        axes[i].imshow(img_display.permute(1, 2, 0).numpy())
        axes[i].set_title(f"Class label: {label}", fontsize=10)
        axes[i].axis("off")

    out_path = os.path.join(OUT_DIR, "task3_evidence.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"\nSample visualisation saved to {out_path}")
    plt.show()

except Exception as exc:
    print(f"\nError loading dataset: {exc}")
    print("Ensure 'scipy' is installed:  pip install scipy")
