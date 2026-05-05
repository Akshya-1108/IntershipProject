"""Task 4: Preprocess text descriptions into tokenised and encoded representations.

Why CLIP?
---------
CLIP (Contrastive Language–Image Pretraining, Radford et al., 2021) is the
text encoder used inside Stable Diffusion.  Its tokeniser and text model are
publicly available under 'openai/clip-vit-base-patch32' on Hugging Face.

Using the same encoder as SD ensures that the embeddings produced here are
directly compatible with:
  - The cross-attention layers in the SD UNet (Task 1).
  - The CrossAttentionText module in the attention-enhanced GAN (Task 5).
  - The end-to-end pipeline in Task 6.

Tokenisation
------------
The CLIPTokenizer converts a string into a sequence of integer token IDs:

    "a pink primrose"  ->  [49406, 320, 3689, 22517, 49407, 0, 0, ...]

Special tokens:
  49406  = <|startoftext|>   (BOS — beginning of sequence)
  49407  = <|endoftext|>     (EOS — end of sequence)
  0      = padding token to fill up to max_length=77

77 is the maximum context length of the CLIP text transformer.

Text encoding
-------------
CLIPTextModel is a 12-layer transformer.  It maps the token ID sequence to a
dense tensor of shape (batch, 77, 768):

    batch  — one row per description
    77     — one hidden vector per token position (including padding)
    768    — hidden dimension of the CLIP-ViT-B/32 text transformer

The resulting tensor is what Stable Diffusion calls 'encoder_hidden_states'
and uses as the key/value sequence in the UNet's cross-attention layers.
"""

import torch
from transformers import CLIPTokenizer, CLIPTextModel

MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def encode(descriptions: list[str], tokenizer=None, text_encoder=None):
    """Tokenise and encode a list of text descriptions.

    Parameters
    ----------
    descriptions  : list of plain-text strings (one per sample)
    tokenizer     : optional pre-loaded CLIPTokenizer (avoids re-downloading)
    text_encoder  : optional pre-loaded CLIPTextModel (avoids re-downloading)

    Returns
    -------
    tokens     : BatchEncoding with input_ids [B, 77] and attention_mask [B, 77]
    embeddings : torch.Tensor [B, 77, 768] — the encoder's last hidden states
    """
    if tokenizer is None:
        tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)
    if text_encoder is None:
        text_encoder = CLIPTextModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()

    # padding="max_length" ensures every batch element has the same 77-token
    # length so tensors can be stacked.  truncation=True silently discards
    # tokens beyond position 77 (rare for short flower descriptions).
    tokens = tokenizer(
        descriptions,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        # last_hidden_state: [B, 77, 768] — positional representations of
        # every token, already contextualised by self-attention.
        out = text_encoder(**tokens)

    return tokens, out.last_hidden_state


def main():
    """Demonstrate tokenisation and encoding for two flower descriptions."""
    tokenizer    = CLIPTokenizer.from_pretrained(MODEL_NAME)
    text_encoder = CLIPTextModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()

    # Sample descriptions that reflect the caption template used in Task 1
    # and the prompt style used in Tasks 5 and 6.
    descriptions = [
        "a high-quality photo of a pink primrose",
        "a close-up of a tiger lily with orange petals",
    ]

    tokens, embeddings = encode(descriptions, tokenizer, text_encoder)

    print("\n--- Task 4: Tokenisation + Encoding ---")
    print(f"Model        : {MODEL_NAME}")
    print(f"Device       : {DEVICE}")
    print(f"Max length   : 77 tokens (CLIP context window)")

    for i, text in enumerate(descriptions):
        ids  = tokens.input_ids[i][:12].tolist()
        toks = tokenizer.convert_ids_to_tokens(ids)
        print(f"\n[{i}] Input text  : {text}")
        print(f"    Token IDs   : {ids}")
        print(f"    Token words : {toks}")

    print(f"\nEmbedding tensor shape : {tuple(embeddings.shape)}")
    print(f"  -> (batch={embeddings.shape[0]}, tokens=77, hidden_dim=768)")
    print(f"Embedding dtype        : {embeddings.dtype}")
    print(f"Embedding[0, 0, :5]    : {embeddings[0, 0, :5].tolist()}")
    print("\nThese embeddings serve as cross-attention conditioning in Tasks 5 and 6.")


if __name__ == "__main__":
    main()
