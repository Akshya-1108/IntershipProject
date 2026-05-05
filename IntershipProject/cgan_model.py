"""Task 2: Conditional GAN (CGAN) architecture for Oxford Flowers-102.

Architecture rationale
----------------------
Both the Generator and Discriminator are fully-connected (MLP) networks.
A convolutional architecture would give higher-quality images but an MLP
is easier to inspect and debug during an internship project, and 128x128
outputs are still achievable given enough depth.

Conditioning mechanism
----------------------
Each sample carries a class label (0-101 for 102 flower species).
Label conditioning is done via a learned nn.Embedding table:
  - Generator  : concatenates latent noise z  with class embedding c -> input vector
  - Discriminator: concatenates flattened image with class embedding c -> input vector

This follows the original CGAN paper (Mirza & Osindero, 2014) exactly.
The embedding dimension equals num_classes so that every class gets a unique,
independently-learnable direction in the conditioning space.

Inputs / outputs
----------------
Generator   : (z: [B, latent_dim], labels: [B]) -> image: [B, 3, 128, 128]
Discriminator: (img: [B, 3, 128, 128], labels: [B]) -> score: [B, 1]  in (0,1)
"""

import torch
import torch.nn as nn


class Generator(nn.Module):
    """MLP generator conditioned on integer class labels.

    The class label is embedded into a dense vector and concatenated with
    the latent noise before being passed through the generation network.
    Batch normalisation is applied after the first two hidden layers to
    stabilise gradients early in training.
    """

    def __init__(self, num_classes: int, latent_dim: int = 100):
        super().__init__()
        # One embedding vector per class; dim = num_classes keeps the
        # conditioning space large enough to separate all 102 categories.
        self.label_emb = nn.Embedding(num_classes, num_classes)

        # Progressive widening (256 -> 512 -> 1024) lets the network build
        # coarse structure first and add detail in deeper layers.
        self.model = nn.Sequential(
            nn.Linear(latent_dim + num_classes, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2, inplace=True),
            # Output size = 3 channels * 128 * 128 = 49,152
            nn.Linear(1024, 128 * 128 * 3),
            # Tanh maps the output to [-1, 1] to match normalised image range
            nn.Tanh(),
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        c = self.label_emb(labels)              # [B, num_classes]
        x = torch.cat([noise, c], dim=1)        # [B, latent_dim + num_classes]
        img = self.model(x)                     # [B, 3*128*128]
        return img.view(img.size(0), 3, 128, 128)


class Discriminator(nn.Module):
    """MLP discriminator that evaluates (image, label) pairs.

    Takes a flattened image concatenated with the class embedding and
    outputs a single real/fake probability score.  The class label is fed
    in here too (not just in the generator) so the discriminator can learn
    to penalise class-mismatched pairs as well as low-quality images.
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)

        # Narrowing architecture (512 -> 256 -> 1) mirrors the generator in
        # reverse; the sigmoid at the end produces a probability in (0, 1).
        self.model = nn.Sequential(
            nn.Linear(num_classes + 128 * 128 * 3, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, img: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        img_flat = img.view(img.size(0), -1)    # [B, 3*128*128]
        c = self.label_emb(labels)              # [B, num_classes]
        x = torch.cat([img_flat, c], dim=1)
        return self.model(x)                    # [B, 1]
