"""Task 2: Train a Conditional GAN (CGAN) on Oxford Flowers-102.

The generator and discriminator both receive the integer class label as an
additional input, so image generation can be steered by flower category.
In Task 6 the pipeline maps a text prompt to a class ID and passes it here.

Training details
----------------
Optimiser : Adam with betas=(0.5, 0.999).
  - beta1=0.5 (instead of the default 0.9) dampens momentum so the
    discriminator does not overpower the generator early in training —
    a standard GAN stabilisation trick from DCGAN (Radford et al., 2015).
  - beta2=0.999 is kept at the default to maintain a stable second-moment
    estimate of the gradients.

Loss : Binary cross-entropy (BCELoss).
  - Real labels are set to 1, fake labels to 0.
  - The discriminator loss averages the real and fake terms so neither
    dominates.

Preprocessing
-------------
Images are resized to 128x128 and normalised to [-1, 1] (mean=0.5, std=0.5
per channel).  This matches the Tanh output of the generator so real and
fake images live in the same value range during discriminator evaluation.

drop_last=True is set on the DataLoader so every batch has exactly BATCH_SIZE
samples; this avoids BatchNorm errors on the last partial batch.

Checkpointing
-------------
Generator weights and a 4x4 sample grid are saved every 5 epochs and at the
final epoch.  Sample grids use normalize=True so the [-1,1] tensor range is
rescaled to a displayable [0,1] PNG.
"""

import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from cgan_model import Generator, Discriminator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE  = 32
LATENT_DIM  = 100   # dimension of the noise vector fed to the generator
NUM_CLASSES = 102   # one class per flower species in Flowers-102
LR          = 2e-4  # learning rate for both G and D
EPOCHS      = 10
DATA_ROOT   = "./Data"
OUT_DIR     = "./Outputs/cgan"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------
# Resize to a fixed 128x128 so all tensors in a batch have identical shape.
# Normalize to [-1, 1] to match the generator's Tanh output range.
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

dataset    = datasets.Flowers102(
    root=DATA_ROOT, split="train", download=True, transform=transform
)
# drop_last prevents partial batches that would break BatchNorm in the generator
dataloader = DataLoader(
    dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True
)

# ---------------------------------------------------------------------------
# Model, loss, optimisers
# ---------------------------------------------------------------------------
generator     = Generator(num_classes=NUM_CLASSES, latent_dim=LATENT_DIM).to(DEVICE)
discriminator = Discriminator(num_classes=NUM_CLASSES).to(DEVICE)

adversarial_loss = nn.BCELoss()

# Adam betas=(0.5, 0.999) are the standard GAN optimiser settings.
opt_G = torch.optim.Adam(generator.parameters(),     lr=LR, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(discriminator.parameters(), lr=LR, betas=(0.5, 0.999))

print(f"Training CGAN on: {DEVICE}")
print(f"  Dataset : Oxford Flowers-102  ({len(dataset)} images, {NUM_CLASSES} classes)")
print(f"  Epochs  : {EPOCHS}   Batch size: {BATCH_SIZE}   Latent dim: {LATENT_DIM}\n")

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
for epoch in range(EPOCHS):
    for i, (imgs, labels) in enumerate(dataloader):
        bsz       = imgs.size(0)
        real_imgs = imgs.to(DEVICE)
        labels    = labels.to(DEVICE)

        # Target tensors: 1 for real samples, 0 for generated samples
        valid = torch.ones(bsz, 1, device=DEVICE)
        fake  = torch.zeros(bsz, 1, device=DEVICE)

        # --- Generator update ------------------------------------------------
        # Goal: fool the discriminator into classifying generated images as real
        opt_G.zero_grad()
        z        = torch.randn(bsz, LATENT_DIM, device=DEVICE)
        gen_imgs = generator(z, labels)
        g_loss   = adversarial_loss(discriminator(gen_imgs, labels), valid)
        g_loss.backward()
        opt_G.step()

        # --- Discriminator update --------------------------------------------
        # Goal: correctly classify real images as real and generated as fake.
        # Averaging real and fake losses gives each equal weight.
        opt_D.zero_grad()
        real_loss = adversarial_loss(discriminator(real_imgs, labels), valid)
        fake_loss = adversarial_loss(discriminator(gen_imgs.detach(), labels), fake)
        d_loss    = 0.5 * (real_loss + fake_loss)
        d_loss.backward()
        opt_D.step()

    print(f"[Epoch {epoch + 1:>2}/{EPOCHS}]  D loss: {d_loss.item():.4f}  G loss: {g_loss.item():.4f}")

    # Checkpoint and sample grid every 5 epochs and at the final epoch
    if epoch % 5 == 0 or epoch == EPOCHS - 1:
        torch.save(
            generator.state_dict(),
            os.path.join(OUT_DIR, f"generator_epoch_{epoch}.pth"),
        )
        with torch.no_grad():
            z          = torch.randn(16, LATENT_DIM, device=DEVICE)
            gen_labels = torch.randint(0, NUM_CLASSES, (16,), device=DEVICE)
            samples    = generator(z, gen_labels)
            # normalize=True rescales [-1,1] tensors to [0,1] for PNG display
            save_image(
                samples.data,
                os.path.join(OUT_DIR, f"sample_epoch_{epoch}.png"),
                nrow=4, normalize=True,
            )
        print(f"  -> Checkpoint + sample grid saved to {OUT_DIR}")

print("\nCGAN training complete.")
