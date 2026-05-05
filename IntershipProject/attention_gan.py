"""Task 5: Attention-enhanced GAN for text-conditioned flower generation.

This module extends the Task-2 CGAN with two attention mechanisms that let
the generator focus on relevant spatial regions and text tokens:

1. Self-attention (SAGAN-style)
   Added to the generator's mid-resolution feature map (16x16) and to the
   discriminator's convolutional features.  It allows each spatial position
   to attend to all other positions, capturing long-range dependencies such
   as petal symmetry and stem curvature that a purely local convolution misses.
   Reference: Zhang et al., "Self-Attention Generative Adversarial Networks",
   ICML 2019.

2. Cross-attention over CLIP text embeddings
   Added after the 32x32 up-sampling block in the generator.  The feature map
   queries the 32-token CLIP sequence (encoded in Task 4), so each spatial
   location can pull in the most relevant textual signal.  This replaces the
   integer class-label conditioning used in Task 2 with open-vocabulary
   natural-language conditioning.

Hyperparameter choices
-----------------------
latent_dim=128   : larger noise space than Task-2 (100) to give the generator
                   more freedom when combined with the text conditioning.
img_size=64      : deliberately smaller than Task-2 (128) so the model trains
                   end-to-end in minutes on a laptop GPU (RTX 3050).
epochs=2         : short demo run; the generate_report_figures.py script runs
                   the full 50-epoch version for the final report.
max_batches=30   : caps each epoch to ~30 x 16 = 480 samples — enough to see
                   the attention modules activate without a long wait.

Model selection for text encoder
----------------------------------
CLIP ViT-B/32 ('openai/clip-vit-base-patch32') is used as the frozen text
encoder.  It is the same encoder embedded in Stable Diffusion, so embeddings
are compatible with the LoRA fine-tuned UNet in Task 1 and with pipeline.py.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Flowers102
from torchvision.utils import save_image
from transformers import CLIPTokenizer, CLIPTextModel

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = "./Outputs/attn_gan"
os.makedirs(OUT_DIR, exist_ok=True)

# Human-readable names for the first 10 Flowers-102 classes, used when
# constructing caption strings.  Classes 10-101 fall back to "flower class N".
FLOWER_NAMES = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells",
    "sweet pea", "english marigold", "tiger lily", "moon orchid",
    "bird of paradise", "monkshood", "globe thistle",
]


# ---------------------------------------------------------------------------
# Attention modules
# ---------------------------------------------------------------------------

class SelfAttention2d(nn.Module):
    """SAGAN-style self-attention for H x W spatial feature maps.

    Mechanism
    ---------
    For an input feature map x of shape (B, C, H, W):
      1. Project x to query Q  (C//8 channels) and key K (C//8 channels)
         using 1x1 convolutions — reducing channels lowers memory from O(HW*C)
         to O(HW*C/8).
      2. Compute attention weights A = softmax(Q^T K) of shape (B, HW, HW).
         Each of the HW positions attends to every other position.
      3. Apply the attention to the full-channel value V: out = V * A^T.
      4. Scale the residual by a learnable scalar gamma (initialised to 0 so
         the module starts as an identity and grows its influence gradually).

    This lets the model capture non-local spatial relationships — for example,
    ensuring that petals on the left and right of a flower are symmetric even
    though they may be separated by many pixels.
    """

    def __init__(self, channels: int):
        super().__init__()
        # Bottleneck projections: C -> C//8 reduces computation by 64x
        self.query = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.key   = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.value = nn.Conv2d(channels, channels,      kernel_size=1)
        # gamma starts at 0 so the module is initially a skip connection
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        q    = self.query(x).view(b, -1, h * w).permute(0, 2, 1)  # (B, HW, C')
        k    = self.key(x).view(b, -1, h * w)                      # (B, C', HW)
        attn = torch.softmax(torch.bmm(q, k), dim=-1)              # (B, HW, HW)
        v    = self.value(x).view(b, -1, h * w)                    # (B, C, HW)
        out  = torch.bmm(v, attn.permute(0, 2, 1)).view(b, c, h, w)
        # Residual connection: output = learned_mix * attention + original
        return self.gamma * out + x


class CrossAttentionText(nn.Module):
    """Cross-attention between a spatial feature map and CLIP text tokens.

    Mechanism
    ---------
    The feature map acts as the query source and the T text-token vectors
    (from CLIP's last_hidden_state) serve as keys and values:

      Q = Conv1x1(feat)    shape (B, HW, C)
      K = Linear(text_emb) shape (B, T, C)
      V = Linear(text_emb) shape (B, T, C)

      A = softmax(Q K^T / sqrt(C))    shape (B, HW, T)
      out = A V                        shape (B, HW, C)

    Each spatial location learns which text tokens (e.g., "pink", "petals")
    are most relevant to it and aggregates the corresponding text features.
    This is the same cross-attention pattern used inside Stable Diffusion's
    UNet (Rombach et al., 2022), adapted here to the smaller GAN context.

    Parameters
    ----------
    feat_channels : C in the feature map (must match the generator block output)
    text_dim      : hidden_size of the CLIP text model (512 for ViT-B/32,
                    768 for ViT-L/14)
    heads         : number of attention heads (kept at 4 for simplicity)
    """

    def __init__(self, feat_channels: int, text_dim: int, heads: int = 4):
        super().__init__()
        self.heads  = heads
        self.to_q   = nn.Conv2d(feat_channels, feat_channels, kernel_size=1)
        self.to_k   = nn.Linear(text_dim, feat_channels)
        self.to_v   = nn.Linear(text_dim, feat_channels)
        self.proj   = nn.Conv2d(feat_channels, feat_channels, kernel_size=1)
        self.gamma  = nn.Parameter(torch.zeros(1))

    def forward(self, feat: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        # Flatten spatial dims for matrix multiplication
        q    = self.to_q(feat).view(b, c, h * w).permute(0, 2, 1)   # (B, HW, C)
        k    = self.to_k(text_emb)                                    # (B, T, C)
        v    = self.to_v(text_emb)                                    # (B, T, C)
        # Scaled dot-product attention (scale prevents softmax saturation)
        scale = c ** -0.5
        attn  = torch.softmax(torch.bmm(q, k.transpose(1, 2)) * scale, dim=-1)
        out   = torch.bmm(attn, v).permute(0, 2, 1).view(b, c, h, w)
        return self.gamma * self.proj(out) + feat


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

class AttnGenerator(nn.Module):
    """Text-conditioned generator with self- and cross-attention.

    Architecture (latent_dim=128, img_size=64)
    ------------------------------------------
    FC(128) -> 256 x 8 x 8
    UpBlock(256 -> 128)  -> 128 x 16 x 16  + SelfAttention2d
    UpBlock(128 -> 64)   ->  64 x 32 x 32  + CrossAttentionText
    UpBlock(64  -> 32)   ->  32 x 64 x 64
    Conv3x3 -> 3 x 64 x 64 (Tanh)
    """

    def __init__(self, latent_dim: int = 128, text_dim: int = 512, img_size: int = 64):
        super().__init__()
        self.img_size = img_size
        # Project latent noise to an initial spatial feature volume
        self.fc = nn.Linear(latent_dim, 256 * 8 * 8)
        self.b1 = self._block(256, 128)          # 8->16
        self.self_attn  = SelfAttention2d(128)   # non-local spatial context
        self.b2 = self._block(128, 64)           # 16->32
        self.cross_attn = CrossAttentionText(64, text_dim)  # text conditioning
        self.b3 = self._block(64, 32)            # 32->64
        self.to_rgb = nn.Conv2d(32, 3, kernel_size=3, padding=1)

    @staticmethod
    def _block(in_c: int, out_c: int) -> nn.Sequential:
        """Nearest-neighbour upsample + conv + BN + LeakyReLU."""
        return nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, z: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, 256, 8, 8)
        x = self.b1(x)
        x = self.self_attn(x)    # attend across all 16x16 positions
        x = self.b2(x)
        x = self.cross_attn(x, text_emb)  # each pixel queries text tokens
        x = self.b3(x)
        return torch.tanh(self.to_rgb(x))  # map to [-1, 1]


# ---------------------------------------------------------------------------
# Discriminator
# ---------------------------------------------------------------------------

class AttnDiscriminator(nn.Module):
    """Discriminator that evaluates (image, text) pairs.

    Uses strided convolutions to downsample the image, inserts a
    SelfAttention2d layer at the 8x8 feature map level, then concatenates
    a pooled text projection before the final linear classification head.
    """

    def __init__(self, text_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),  # 32x32
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 16x16
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 8x8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.self_attn = SelfAttention2d(128)   # non-local discrimination
        self.tail = nn.Sequential(
            nn.Conv2d(128, 256, 4, stride=2, padding=1),  # 4x4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Average-pool text tokens to a single vector, then project to 256-d
        self.text_proj = nn.Linear(text_dim, 256)
        # Concatenated image features (256*4*4) + text features (256) -> 1
        self.fc = nn.Linear(256 * 4 * 4 + 256, 1)

    def forward(self, img: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        h = self.net(img)
        h = self.self_attn(h)
        h = self.tail(h).flatten(1)               # (B, 256*4*4)
        t = self.text_proj(text_emb.mean(dim=1))  # mean-pool over token dim
        return torch.sigmoid(self.fc(torch.cat([h, t], dim=1)))


# ---------------------------------------------------------------------------
# Dataset wrapper: produces (image, caption) pairs
# ---------------------------------------------------------------------------

class CaptionedFlowers(Dataset):
    """Wraps Flowers102 to yield (image_tensor, caption_string) pairs."""

    def __init__(self, root: str, img_size: int = 64):
        self.inner = Flowers102(
            root=root, split="train", download=True,
            transform=transforms.Compose([
                transforms.Resize(img_size),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]),
        )

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, idx: int):
        img, label = self.inner[idx]
        name = FLOWER_NAMES[label] if label < len(FLOWER_NAMES) else f"flower class {label}"
        return img, f"a photo of a {name}"


# ---------------------------------------------------------------------------
# Helper: encode a batch of captions into CLIP embeddings
# ---------------------------------------------------------------------------

def _encode_texts(texts, tokenizer, text_encoder) -> torch.Tensor:
    """Return last_hidden_state (B, T, hidden_size) for a list of strings."""
    tok = tokenizer(
        list(texts), padding="max_length", max_length=32,
        truncation=True, return_tensors="pt",
    ).to(DEVICE)
    with torch.no_grad():
        return text_encoder(**tok).last_hidden_state


# ---------------------------------------------------------------------------
# Training entry point (short demo run)
# ---------------------------------------------------------------------------

def train(
    epochs: int = 2,
    batch_size: int = 16,
    latent_dim: int = 128,
    img_size: int = 64,
    max_batches: int = 30,
):
    """Train the attention-GAN for a short demo run.

    Parameters
    ----------
    epochs      : number of full passes over the truncated dataset
    batch_size  : samples per gradient step
    latent_dim  : dimension of the noise vector
    img_size    : spatial resolution of generated images (H = W)
    max_batches : maximum batches processed per epoch (caps wall time)
    """
    # Load the frozen CLIP text encoder (Task 4 component)
    tokenizer    = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE).eval()
    text_dim     = text_encoder.config.hidden_size  # 512 for ViT-B/32

    G    = AttnGenerator(latent_dim, text_dim, img_size).to(DEVICE)
    D    = AttnDiscriminator(text_dim).to(DEVICE)
    optG = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce  = nn.BCELoss()

    loader = DataLoader(
        CaptionedFlowers("./Data", img_size),
        batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True,
    )

    for epoch in range(epochs):
        for i, (imgs, captions) in enumerate(loader):
            if i >= max_batches:
                break
            imgs     = imgs.to(DEVICE)
            text_emb = _encode_texts(captions, tokenizer, text_encoder)
            bsz      = imgs.size(0)
            valid    = torch.ones(bsz, 1, device=DEVICE)
            fake     = torch.zeros(bsz, 1, device=DEVICE)

            # Generator step
            optG.zero_grad()
            z     = torch.randn(bsz, latent_dim, device=DEVICE)
            gen   = G(z, text_emb)
            g_loss = bce(D(gen, text_emb), valid)
            g_loss.backward()
            optG.step()

            # Discriminator step
            optD.zero_grad()
            real_loss = bce(D(imgs, text_emb), valid)
            fake_loss = bce(D(gen.detach(), text_emb), fake)
            d_loss    = 0.5 * (real_loss + fake_loss)
            d_loss.backward()
            optD.step()

        print(
            f"[AttnGAN epoch {epoch + 1}/{epochs}]  "
            f"D loss: {d_loss.item():.4f}  G loss: {g_loss.item():.4f}"
        )

        # Save a sample grid for visual inspection after each epoch
        with torch.no_grad():
            sample_prompts = [f"a photo of a {n}" for n in FLOWER_NAMES[:8]]
            emb     = _encode_texts(sample_prompts, tokenizer, text_encoder)
            z       = torch.randn(len(sample_prompts), latent_dim, device=DEVICE)
            samples = G(z, emb)
            save_image(
                samples,
                os.path.join(OUT_DIR, f"attn_epoch_{epoch}.png"),
                nrow=4, normalize=True,
            )

    # Persist generator weights for pipeline.py (Task 6)
    torch.save(G.state_dict(), os.path.join(OUT_DIR, "attn_generator.pth"))
    print(f"\nAttention-GAN weights and sample grids saved to {OUT_DIR}")


if __name__ == "__main__":
    train()
