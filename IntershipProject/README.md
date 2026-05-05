# Botanical AI — Text-to-Image Generation on Oxford Flowers-102

Internship project (ElevanceSkills) covering six interconnected tasks on
conditional image generation using deep learning.  All components are built
around the Oxford Flowers-102 public dataset and produce a unified
text-to-image pipeline as the final deliverable.

---

## Project overview

| Task | Topic | Script(s) | Output |
|------|-------|-----------|--------|
| 1 | LoRA fine-tune Stable Diffusion on flowers | `fine_tune_lora.py` | `Outputs/lora/` |
| 2 | Conditional GAN (class-label conditioned) | `cgan_model.py`, `train_cgan.py` | `Outputs/cgan/` |
| 3 | Dataset analysis — classes, resolution, samples | `dataAnalysis.py` | `Outputs/task3_evidence.png` |
| 4 | Text preprocessing — CLIP tokenisation + encoding | `tokenization.py` | console output |
| 5 | Attention-enhanced GAN (self + cross attention) | `attention_gan.py` | `Outputs/attn_gan/` |
| 6 | End-to-end pipeline + Gradio UI | `pipeline.py`, `app.py` | `Outputs/pipeline/` |
| — | **Model comparison**: CGAN vs Attention-GAN | `compare_models.py` | `Outputs/comparison/` |
| — | **Dataset & model insights** (visualisations) | `visualize_insights.py` | `Outputs/insights/` |

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv gen_venv
gen_venv\Scripts\activate        # Windows
# source gen_venv/bin/activate   # macOS / Linux
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Verify the environment

```bash
python check_setup.py
```

Expected output confirms PyTorch version, GPU availability, and installed
library versions.

### Dataset

The Oxford Flowers-102 dataset is downloaded automatically by `torchvision`
into `./Data` the first time any script runs.  No manual download is required.
Subsequent runs reuse the cached copy.

---

## Running each task

```bash
# Task 3 — dataset analysis (start here to verify data loads correctly)
python dataAnalysis.py

# Task 4 — text tokenisation and CLIP encoding
python tokenization.py

# Task 2 — train the Conditional GAN
python train_cgan.py

# Task 5 — train the Attention-enhanced GAN (short demo run)
python attention_gan.py

# Task 1 — LoRA fine-tune Stable Diffusion (GPU recommended)
python fine_tune_lora.py

# Task 6 — CLI inference (GAN backend)
python pipeline.py --prompt "a tiger lily in bloom" --backend gan

# Task 6 — CLI inference (Stable Diffusion + LoRA backend)
python pipeline.py --prompt "a tiger lily in bloom" --backend sd

# Task 6 — interactive Gradio web UI
python app.py

# Model comparison — CGAN vs Attention-GAN (loss curves, image grids, IS scores)
python compare_models.py

# Dataset & model visualisations — 5 insight figures
python visualize_insights.py
```

---

## Architecture summary

### Task 1 — LoRA Fine-tuning (Stable Diffusion)

Pre-trained model: `runwayml/stable-diffusion-v1-5`

Low-Rank Adaptation (LoRA) injects small trainable matrices into the UNet's
attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`) while keeping all
other parameters frozen.  This reduces trainable parameters from ~860 M to
~2.3 M, making fine-tuning feasible on an 8 GB laptop GPU.

Preprocessing: resize → 512×512, center-crop, normalise to [-1, 1].
Captions are generated from integer class labels using a template:
`"a high quality photo of a <flower name>, bokeh, natural light"`.

### Task 2 — Conditional GAN (CGAN)

Architecture: fully-connected (MLP) Generator and Discriminator.
Conditioning: integer class label (0–101) embedded via `nn.Embedding` and
concatenated with the noise vector / flattened image before processing.
Loss: Binary cross-entropy with Adam (betas=0.5, 0.999).
Output resolution: 128×128 RGB images.

### Task 3 — Dataset Analysis

Dataset: Oxford Flowers-102 (Nilsback & Zisserman, 2008)
- 8,189 images across 102 flower species
- Images standardised to 128×128 pixels
- Average ~80 images per class

Preprocessing: resize → 128×128, normalise to [-1, 1].

### Task 4 — Text Preprocessing

Model: CLIP ViT-B/32 (`openai/clip-vit-base-patch32`)
- Tokeniser: text → token IDs (max 77 tokens, padded/truncated)
- Text encoder: token IDs → [B, 77, 768] embedding tensor
- Output embeddings are the cross-attention conditioning signal for Tasks 5 and 6.

### Task 5 — Attention-enhanced GAN

Extends the Task-2 CGAN with two attention mechanisms:

**Self-attention (SelfAttention2d):** SAGAN-style module inserted at the
16×16 feature map level.  Each spatial position can attend to all others,
capturing long-range dependencies (petal symmetry, stem curvature).

**Cross-attention (CrossAttentionText):** Inserted after the 32×32
up-sampling block.  The feature map queries CLIP text tokens so that each
pixel location can draw on the most relevant part of the prompt.

Text encoder: frozen CLIP ViT-B/32 (same as Task 4).
Output resolution: 64×64 RGB images (smaller than Task 2 to fit in VRAM).

### Task 6 — End-to-end Pipeline

Integrates all components behind a single `generate(prompt, backend)` API:

- `backend="gan"`:  CLIP encoding (Task 4) → Attention-GAN (Task 5)
- `backend="sd"` :  CLIP encoding (Task 4) → SD + LoRA UNet (Task 1)

The Gradio UI (`app.py`) exposes both backends through a browser interface
with prompt input, backend selection, and diffusion parameter controls.

### Model comparison (`compare_models.py`)

Trains both the baseline CGAN and the Attention-GAN for an equal budget
(2 epochs × 20 batches) and produces three comparison figures:

| Figure | Content |
|--------|---------|
| `fig_comparison_losses.png` | G loss and D loss curves for both models on the same axes with a smoothed overlay and Nash equilibrium reference line |
| `fig_comparison_images.png` | Side-by-side image grids — same flower class per column, CGAN (top row) vs Attention-GAN (bottom row) |
| `fig_comparison_is.png` | Inception Score bar chart with error bars; quantifies diversity and realism |

**Key insight:** even with an equal training budget the Attention-GAN achieves
higher IS because CLIP text embeddings carry richer class information than a
single integer label.

### Dataset & model insights (`visualize_insights.py`)

Produces five visualisation figures using Matplotlib and Seaborn:

| Figure | Content | Insight |
|--------|---------|---------|
| `fig1_class_distribution.png` | Bar chart of images per class (all 102 + named zoom) | Dataset is imbalanced; rare classes under-represented |
| `fig2_pixel_statistics.png` | Per-pixel mean & std heatmaps for R, G, B channels | Flowers centred; petal region has highest variance |
| `fig3_sample_grid.png` | 10 classes × 5 random samples each | High intra-class variation; prototype memorisation fails |
| `fig4_embedding_pca.png` | PCA of CLIP pooled embeddings for named classes | Semantically similar flowers cluster in embedding space |
| `fig5_channel_histograms.png` | Overlay RGB pixel value histograms | Red/Green dominate; blue channel under-represented |

---

## Preprocessing summary

All scripts apply the same core preprocessing sequence:

1. **Resize** to a fixed resolution (128×128 for GAN tasks, 512×512 for SD).
2. **CenterCrop** to guarantee exact square tensors.
3. **ToTensor** — converts PIL uint8 image to float32 in [0, 1].
4. **Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])** — maps [0, 1] → [-1, 1]
   to match the Tanh output of the generator and the VAE input convention.

---

## Notes

- All scripts auto-detect CUDA; they fall back to CPU so they at least
  import and run without a GPU.  The SD paths are only practical on GPU.
- `fine_tune_lora.py` runs for `MAX_STEPS=200` as a demo.  Increase to
  1000–2000 for a real fine-tuning run.
- The attention-GAN trains with `max_batches=30` per epoch (≈480 images).
  Run `generate_report_figures.py` for the full 50-epoch training with
  Inception Score tracking.
- `generate_report_figures.py` produces the two figures used in the report:
  Fig 5.1 (8×8 sample grid at epoch 50) and Fig 5.2 (IS progression curve).
