"""Task 6 – Gradio web UI for the end-to-end text-to-image pipeline.

Wraps pipeline.py in an interactive browser interface so the user can:
  - Type any text prompt describing a flower.
  - Select between the fast Attention-GAN backend (Task 5) and the
    high-quality Stable Diffusion + LoRA backend (Task 1).
  - Adjust the number of diffusion steps and guidance scale (SD only).

The UI delegates all model logic to pipeline.run_gan() and pipeline.run_sd();
app.py itself contains no model code, keeping concerns separated.

Run with:
    python app.py
A shareable public link is printed to the console (share=True).
"""

import gradio as gr

from pipeline import run_gan, run_sd


def generate(prompt: str, backend: str, steps: int, guidance: float):
    """Route the user's request to the appropriate backend.

    Parameters
    ----------
    prompt   : text description entered by the user
    backend  : radio button value ("Attention-GAN (fast)" or "Stable Diffusion + LoRA")
    steps    : number of DDIM denoising steps (used by SD backend only)
    guidance : classifier-free guidance scale (used by SD backend only)

    Returns
    -------
    PIL.Image : the generated image (Gradio converts it to a displayable PNG)
    """
    if backend == "Attention-GAN (fast)":
        return run_gan(prompt)
    return run_sd(prompt, steps=int(steps), guidance=float(guidance))


interface = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(
            label="Prompt",
            placeholder="e.g. a tiger lily in bloom, soft lighting, 4k",
        ),
        gr.Radio(
            choices=["Stable Diffusion + LoRA", "Attention-GAN (fast)"],
            value="Stable Diffusion + LoRA",
            label="Backend",
        ),
        gr.Slider(10, 50, value=25, step=1,   label="Diffusion steps (SD only)"),
        gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Guidance scale (SD only)"),
    ],
    outputs=gr.Image(label="Generated image"),
    title="Botanical AI — Text-to-Image Pipeline (Task 6)",
    description=(
        "Enter a flower description and choose a backend.\n\n"
        "• Stable Diffusion + LoRA: high-quality 512×512 output, requires GPU.\n"
        "• Attention-GAN (fast): lightweight 64×64 output, runs on CPU."
    ),
    examples=[
        ["a close-up of a pink primrose with morning dew", "Stable Diffusion + LoRA", 25, 7.5],
        ["a tiger lily in bloom, bokeh background",        "Stable Diffusion + LoRA", 30, 8.0],
        ["a moon orchid on a white background",            "Attention-GAN (fast)",    25, 7.5],
    ],
)

if __name__ == "__main__":
    interface.launch(share=True)
