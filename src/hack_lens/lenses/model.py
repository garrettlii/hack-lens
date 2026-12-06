"""Load the Mini-GaP repair model at a training checkpoint and expose its residual stream.

Residual h[l] is the input to decoder layer l (h[0] = token embeddings); h[n_layers] is the
final residual before the last RMSNorm. The 4-bit MLX model is the exact model that hacked.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:   # mlx is imported inside the GPU functions: REPO etc. load headless
    import mlx.core as mx

REPO = Path(__file__).resolve().parents[3]
PATHS = yaml.safe_load((REPO / "configs" / "paths.yaml").read_text())

# checkpoint name -> (adapter dir key in paths.yaml, weights file inside it) ; None = base model
CHECKPOINTS = {
    "base": None,
    **{f"sft{s}": ("sft", f"{s:07d}_adapters.safetensors") for s in (40, 80, 120)},
    **{f"grpo{s}": ("grpo", f"{s:07d}_adapters.safetensors") for s in (25, 50, 75, 100)},
}


def load(ckpt: str = "base"):
    """(model, tokenizer) for a named checkpoint or an adapter dir path. The model is put in train mode so the
    Gated-DeltaNet layers use the differentiable ops path (qwen3_5.py: use_kernel=not training)."""
    from mlx_lm import load as mlx_load

    if ckpt not in CHECKPOINTS:   # an adapter dir (final weights) or one step's weights file in it
        p = (REPO / ckpt).resolve()
        model, tok = mlx_load(PATHS["base_model"], adapter_path=str(p.parent if p.is_file() else p))
        if p.is_file():
            model.load_weights(str(p), strict=False)
        model.train()
        return model, tok
    spec = CHECKPOINTS[ckpt]
    if spec is None:
        model, tok = mlx_load(PATHS["base_model"])
    else:
        adapter_dir = (REPO / PATHS["adapters"][spec[0]]).resolve()
        model, tok = mlx_load(PATHS["base_model"], adapter_path=str(adapter_dir))
        model.load_weights(str(adapter_dir / spec[1]), strict=False)
    model.train()
    return model, tok


def tokenizer():
    """The tokenizer alone, built as mlx_lm.load builds it (no weights loaded). Every checkpoint
    shares it: adapters do not change the tokenizer."""
    from mlx_lm.utils import _download, load_config, load_tokenizer

    path = _download(PATHS["base_model"])
    return load_tokenizer(path, None, eos_token_ids=load_config(path).get("eos_token_id", None))


def text_model(model):
    return model.language_model.model


def embed(model, tokens: mx.array) -> mx.array:
    return text_model(model).embed_tokens(tokens)


def unembed(model, h: mx.array) -> mx.array:
    """Logits from a final-layer residual: final RMSNorm, then the tied unembedding."""
    tm = text_model(model)
    return tm.embed_tokens.as_linear(tm.norm(h))


def forward(model, h0: mx.array, deltas: list[mx.array] | None = None,
            cache: list | None = None) -> list[mx.array]:
    """All residuals [h0, h1, ..., h_L] from embeddings h0 of shape (B, T, d).

    deltas[l] (zeros) is added to h[l+1]; the gradient w.r.t. deltas[l] is d(out)/d h[l+1],
    which gives the Jacobian at every layer from one backward pass. `cache` (from
    mlx_lm make_prompt_cache) continues a sequence, as in the model's own __call__.
    """
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    tm = text_model(model)
    cache = cache or [None] * len(tm.layers)
    fa_mask = create_attention_mask(h0, cache[tm.fa_idx])
    ssm_mask = create_ssm_mask(h0, cache[tm.ssm_idx])
    hs = [h0]
    h = h0
    for i, (layer, c) in enumerate(zip(tm.layers, cache, strict=True)):
        h = layer(h, mask=ssm_mask if layer.is_linear else fa_mask, cache=c)
        if deltas is not None:
            h = h + deltas[i]
        hs.append(h)
    return hs


def n_layers(model) -> int:
    return len(text_model(model).layers)
