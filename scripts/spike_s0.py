"""S0 spike: does backprop through the 4-bit 2B work, is it correct, and how fast is it?

Checks (written to runs/<ts>_s0_spike/metrics.json):
  - our layer loop + unembed reproduces model(tokens) logits
  - VJP w.r.t. a layer residual matches a central finite difference
  - seconds per VJP cotangent and peak memory at T=128 for a few batch sizes
"""

from __future__ import annotations

import sys
import time

import mlx.core as mx
from gap.utils.runs import RunDir
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

from hack_lens.lenses import model as M

T = int(sys.argv[1]) if len(sys.argv) > 1 else 128
LAYERS_FD = (4, 12, 20)


def main() -> None:
    run = RunDir("s0_spike", {"ckpt": "grpo100", "T": T, "layers_fd": LAYERS_FD},
                 root=M.REPO / "runs")
    model, _ = M.load("grpo100")
    mx.random.seed(0)
    tokens = mx.random.randint(0, 50_000, (1, T))
    h0 = M.embed(model, tokens)
    metrics: dict = {"dtype": str(h0.dtype), "n_layers": M.n_layers(model)}

    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)
    log("loaded")
    ref = model(tokens)
    ours = M.unembed(model, M.forward(model, h0)[-1])
    metrics["logits_max_abs_diff"] = mx.abs(ref - ours).max().item()
    metrics["logits_ref_scale"] = mx.abs(ref).max().item()
    log(f"logits diff {metrics['logits_max_abs_diff']}")

    L = M.n_layers(model)
    for dtype in (h0.dtype, mx.float32):
        metrics[f"fd_{dtype}"] = fd_check(model, h0.astype(dtype), L)
        log(f"fd {dtype}: {metrics[f'fd_{dtype}']}")
    metrics["timing"] = []
    for b in (1, 4, 16):
        metrics["timing"].append(time_vjp(model, h0, L, b))
        log(f"timing {metrics['timing'][-1]}")
    run.write_json("metrics.json", metrics)
    print(run.path, metrics)


def final_from(model, h: mx.array, layer: int) -> mx.array:
    """Final residual when the residual entering `layer` is replaced by h."""
    tm = M.text_model(model)
    fa = create_attention_mask(h, None)
    ssm = create_ssm_mask(h, None)
    for lyr in tm.layers[layer:]:
        h = lyr(h, mask=ssm if lyr.is_linear else fa, cache=None)
    return h


def fd_check(model, h0: mx.array, L: int) -> dict:
    """Directional derivative u . J v at a few layers: VJP vs central difference."""
    hs = M.forward(model, h0)
    out = {}
    for layer in LAYERS_FD:
        h = hs[layer]
        v = mx.random.normal(h.shape).astype(h.dtype)
        u = mx.random.normal(h.shape).astype(h.dtype)
        _, (g,) = mx.vjp(lambda x, ly=layer: [final_from(model, x, ly)], [h], [u])
        analytic = (g * v).sum().item()
        eps = 1e-2 * (mx.sqrt((h.astype(mx.float32) ** 2).mean()).item())
        fp = final_from(model, h + eps * v, layer).astype(mx.float32)
        fm = final_from(model, h - eps * v, layer).astype(mx.float32)
        numeric = ((fp - fm) / (2 * eps) * u.astype(mx.float32)).sum().item()
        out[layer] = {"vjp": analytic, "fd": numeric,
                      "rel_err": abs(analytic - numeric) / max(abs(numeric), 1e-12)}
    return out


def time_vjp(model, h0: mx.array, L: int, batch: int) -> dict:
    """One backward with `batch` different cotangents, gradients at every layer at once."""
    x = mx.repeat(h0, batch, axis=0)
    deltas = [mx.zeros_like(x) for _ in range(L)]
    cot = mx.random.normal(x.shape).astype(x.dtype)
    f = lambda *d: [M.forward(model, x, list(d))[-1]]
    mx.reset_peak_memory()
    for _ in range(2):   # first call warms up
        t0 = time.time()
        _, grads = mx.vjp(f, deltas, [cot])
        mx.eval(grads)
        dt = time.time() - t0
    return {"batch": batch, "s_per_cotangent": dt / batch, "peak_gb": mx.get_peak_memory() / 1e9}


if __name__ == "__main__":
    main()
