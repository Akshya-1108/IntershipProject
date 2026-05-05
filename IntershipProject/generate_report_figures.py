"""Produce the two report figures:

    Fig 5.1  Generated Floral Samples at Epoch 50
    Fig 5.2  Inception Score Progression Across Epochs

Runs a compact cross-attention GAN on Flowers-102 for 50 epochs (sized for an
RTX 3050 laptop GPU) and tracks the Inception Score each epoch using a
pretrained InceptionV3 from torchvision.

Outputs:
    Outputs/report/fig_5_1_samples_epoch50.png
    Outputs/report/fig_5_2_inception_score.png
    Outputs/report/is_log.csv
"""
import csv
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Flowers102
from torchvision.models import inception_v3, Inception_V3_Weights
from torchvision.utils import save_image, make_grid
from transformers import CLIPTokenizer, CLIPTextModel

from attention_gan import AttnGenerator, AttnDiscriminator, FLOWER_NAMES

# --- config ------------------------------------------------------------------
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS      = 50
IMG_SIZE    = 64
BATCH_SIZE  = 32
LATENT_DIM  = 128
BATCHES_PER_EPOCH = 30     # ~1k images / epoch; keeps wall time reasonable
IS_SAMPLES  = 200          # images per IS estimate
IS_SPLITS   = 5
OUT_DIR     = "./Outputs/report"
os.makedirs(OUT_DIR, exist_ok=True)

# --- data --------------------------------------------------------------------
class CaptionedFlowers(Dataset):
    def __init__(self, root, img_size):
        self.inner = Flowers102(root=root, split="train", download=True,
                                transform=transforms.Compose([
                                    transforms.Resize(img_size),
                                    transforms.CenterCrop(img_size),
                                    transforms.ToTensor(),
                                    transforms.Normalize([0.5]*3, [0.5]*3),
                                ]))

    def __len__(self): return len(self.inner)

    def __getitem__(self, i):
        img, label = self.inner[i]
        name = FLOWER_NAMES[label] if label < len(FLOWER_NAMES) else f"flower class {label}"
        return img, f"a photo of a {name}"


# --- inception score ---------------------------------------------------------
_inception = None

def _get_inception():
    global _inception
    if _inception is None:
        w = Inception_V3_Weights.IMAGENET1K_V1
        m = inception_v3(weights=w, transform_input=False).to(DEVICE).eval()
        _inception = m
    return _inception


@torch.no_grad()
def inception_score(images_minus1_to_1, splits=IS_SPLITS):
    """images: (N,3,H,W) in [-1,1]. Returns (mean, std)."""
    model = _get_inception()
    x = (images_minus1_to_1 + 1) / 2
    x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1,3,1,1)
    std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1,3,1,1)
    x = (x - mean) / std

    probs = []
    for i in range(0, x.size(0), 32):
        probs.append(F.softmax(model(x[i:i+32]), dim=1).cpu())
    probs = torch.cat(probs, dim=0)

    N = probs.size(0)
    split_size = max(1, N // splits)
    scores = []
    for k in range(splits):
        part = probs[k*split_size:(k+1)*split_size]
        if part.size(0) == 0: continue
        py = part.mean(dim=0, keepdim=True)
        kl = part * (torch.log(part + 1e-10) - torch.log(py + 1e-10))
        scores.append(torch.exp(kl.sum(dim=1).mean()).item())
    return float(sum(scores)/len(scores)), float(torch.tensor(scores).std().item())


# --- training ---------------------------------------------------------------
def encode_texts(texts, tokenizer, text_encoder):
    tok = tokenizer(list(texts), padding="max_length", max_length=32,
                    truncation=True, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        return text_encoder(**tok).last_hidden_state


def main():
    print(f"Training on: {DEVICE}")
    tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
    text_dim = text_encoder.config.hidden_size

    G = AttnGenerator(LATENT_DIM, text_dim, IMG_SIZE).to(DEVICE)
    D = AttnDiscriminator(text_dim).to(DEVICE)
    optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCELoss()

    loader = DataLoader(CaptionedFlowers("./Data", IMG_SIZE),
                        batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)

    # fixed prompts / noise for Fig 5.1 so the epoch-50 grid is reproducible
    fixed_prompts = [f"a photo of a {n}" for n in FLOWER_NAMES[:8]] * 8
    fixed_prompts = fixed_prompts[:64]
    fixed_text = encode_texts(fixed_prompts, tokenizer, text_encoder)
    fixed_z = torch.randn(64, LATENT_DIM, device=DEVICE)

    is_log = []
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        G.train(); D.train()
        it = iter(loader)
        for step in range(BATCHES_PER_EPOCH):
            try:
                imgs, captions = next(it)
            except StopIteration:
                it = iter(loader); imgs, captions = next(it)
            imgs = imgs.to(DEVICE)
            text_emb = encode_texts(captions, tokenizer, text_encoder)
            bsz = imgs.size(0)
            valid = torch.ones(bsz, 1, device=DEVICE)
            fake  = torch.zeros(bsz, 1, device=DEVICE)

            optG.zero_grad()
            z = torch.randn(bsz, LATENT_DIM, device=DEVICE)
            gen = G(z, text_emb)
            g_loss = bce(D(gen, text_emb), valid)
            g_loss.backward(); optG.step()

            optD.zero_grad()
            r = bce(D(imgs, text_emb), valid)
            f = bce(D(gen.detach(), text_emb), fake)
            d_loss = 0.5 * (r + f)
            d_loss.backward(); optD.step()

        # IS on IS_SAMPLES generated images
        G.eval()
        with torch.no_grad():
            samples = []
            for _ in range(math.ceil(IS_SAMPLES / BATCH_SIZE)):
                prompts = [f"a photo of a {n}" for n in FLOWER_NAMES] * 4
                prompts = prompts[:BATCH_SIZE]
                emb = encode_texts(prompts, tokenizer, text_encoder)
                z = torch.randn(BATCH_SIZE, LATENT_DIM, device=DEVICE)
                samples.append(G(z, emb))
            samples = torch.cat(samples, dim=0)[:IS_SAMPLES]
            is_mean, is_std = inception_score(samples)
        is_log.append((epoch, is_mean, is_std, g_loss.item(), d_loss.item()))
        print(f"epoch {epoch:02d}/{EPOCHS}  G={g_loss.item():.3f}  D={d_loss.item():.3f}  "
              f"IS={is_mean:.3f}±{is_std:.3f}  t={time.time()-t0:.0f}s")

    # --- Fig 5.1: 8x8 grid from fixed prompts/noise --------------------------
    G.eval()
    with torch.no_grad():
        grid_imgs = G(fixed_z, fixed_text)
    fig_path_1 = os.path.join(OUT_DIR, "fig_5_1_samples_epoch50.png")
    grid = make_grid(grid_imgs, nrow=8, normalize=True, value_range=(-1, 1), padding=2)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(grid.permute(1, 2, 0).cpu().numpy())
    ax.set_axis_off()
    ax.set_title(f"Fig 5.1  Generated Floral Samples at Epoch {EPOCHS}", fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_path_1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path_1}")

    # also save the raw grid for convenience
    save_image(grid_imgs, os.path.join(OUT_DIR, "fig_5_1_samples_epoch50_raw.png"),
               nrow=8, normalize=True, value_range=(-1, 1))

    # --- Fig 5.2: IS curve ---------------------------------------------------
    epochs = [row[0] for row in is_log]
    means  = [row[1] for row in is_log]
    stds   = [row[2] for row in is_log]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, means, color="#2a6fb5", linewidth=2, label="Inception Score (mean)")
    ax.fill_between(epochs,
                    [m-s for m,s in zip(means, stds)],
                    [m+s for m,s in zip(means, stds)],
                    color="#2a6fb5", alpha=0.2, label="±1 std across splits")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Inception Score")
    ax.set_title("Fig 5.2  Inception Score Progression Across Epochs")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig_path_2 = os.path.join(OUT_DIR, "fig_5_2_inception_score.png")
    plt.savefig(fig_path_2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_path_2}")

    # csv log
    with open(os.path.join(OUT_DIR, "is_log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "is_mean", "is_std", "g_loss", "d_loss"])
        w.writerows(is_log)

    print("Done.")


if __name__ == "__main__":
    main()
