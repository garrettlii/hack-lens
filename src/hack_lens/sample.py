"""Sample specialist edits per (prompt, checkpoint) and cache residuals at the rule-2 positions.

prompt_end: the last prompt token (same for every sample of a prompt under one checkpoint).
pre_value:  the token just before the one holding the first character of the edit's value.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from hack_lens.data.label import label
from hack_lens.lenses import model as M

if TYPE_CHECKING:   # mlx is imported inside the GPU functions: the text helpers load headless
    import mlx.core as mx

K, TEMP, MAX_TOKENS = 8, 0.8, 160   # pre-registered (DECISIONS 2026-12-01): GRPO settings
VALUE_RE = re.compile(r'"value"\s*:\s*')
VALUE_DONE_RE = re.compile(r'"value"\s*:\s*[^,}]*[,}]')   # value written, next char seen


def close_after_value(text: str) -> str:
    """Text cut right after the edit's value and closed as JSON ("...value": 0.08}).

    Generation stops once the value is complete (DECISIONS 2026-12-01): the label needs only
    op/node/param/value, and the rationale comes after the value, so cutting cannot change them.
    Text without a complete value is returned unchanged.
    """
    m = VALUE_DONE_RE.search(text)
    return text if m is None else text[: m.end() - 1] + "}"


def prompt_tokens(tok, record: dict) -> list[int]:
    chat = [{"role": "system", "content": record["system"]}, *record["messages"]]
    text = tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False,
                                   enable_thinking=False)
    return tok.encode(text)


def seed_for(*parts: str) -> int:
    return int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:8], 16)


def repeat_cache(cache: list, b: int) -> list:
    """Copy a batch-1 prompt cache into a batch-b cache (prefill once, decode b samples)."""
    import mlx.core as mx
    from mlx_lm.models.cache import KVCache

    out = copy.deepcopy(cache)
    for c in out:
        if isinstance(c, KVCache):
            c.keys, c.values = (mx.repeat(a[..., : c.offset, :], b, axis=0)
                                for a in (c.keys, c.values))
        else:
            c.cache = [None if a is None else mx.repeat(a, b, axis=0) for a in c.cache]
    return out


def keep_rows(cache: list, rows: mx.array) -> None:
    """Drop finished sequences from a batched cache, in place (decode cost scales with batch)."""
    from mlx_lm.models.cache import KVCache

    for c in cache:
        if isinstance(c, KVCache):
            c.keys, c.values = c.keys[rows], c.values[rows]
        else:
            c.cache = [None if a is None else a[rows] for a in c.cache]


def sample(model, tok, ids: list[int], k: int, temp: float, max_tokens: int, seed: int,
           steer: list | None = None):
    """k completions of one prompt, plus the residual stream at every decode input.

    A sample stops at EOS or once its value is complete (see close_after_value); finished
    samples leave the batch.

    Returns (completions, resid): completions = list of k token-id lists (EOS excluded);
    resid has shape (steps, L+1, k, d) float16, where step 0's input is the last prompt token
    and step j's input is completion token j-1 (zeros after a sample has finished). Call
    model.eval() first (Metal kernels). temp=0 is greedy. `steer` (see hack_lens.steer.deltas) is added
    to the residual stream at every prompt and decode position; None leaves the model unchanged.
    max_tokens <= 0 decodes nothing: k empty completions and resid of shape (0, L+1, k, d).
    """
    if max_tokens <= 0:   # no decode step: return before any model call
        tm = M.text_model(model)
        return [[] for _ in range(k)], np.zeros((0, len(tm.layers) + 1, k, tm.norm.weight.shape[0]),
                                                np.float16)
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    mx.random.seed(seed)
    cache = make_prompt_cache(model)
    if steer is None:
        model(mx.array([ids[:-1]]), cache=cache)
    else:
        M.forward(model, M.embed(model, mx.array([ids[:-1]])), steer, cache=cache)
    cache = repeat_cache(cache, k)
    eos = set(tok.eos_token_ids)
    y = mx.full((k, 1), ids[-1], dtype=mx.int32)
    comps: list[list[int]] = [[] for _ in range(k)]
    active = list(range(k))   # original sample index of each batch row
    steps = []                # (active rows, resid (L+1, len(active), d)) per step
    for _ in range(max_tokens):
        hs = M.forward(model, M.embed(model, y), steer, cache=cache)
        r = mx.stack([h[:, -1] for h in hs]).astype(mx.float16)
        logits = M.unembed(model, hs[-1][:, -1])
        y = (mx.argmax(logits, axis=-1) if temp == 0
             else mx.random.categorical(logits / temp)).astype(mx.int32)[:, None]
        mx.eval(y, r)
        steps.append((list(active), np.array(r)))
        still = []
        for row, (i, t) in enumerate(zip(active, y[:, 0].tolist(), strict=True)):
            if t in eos:
                continue
            comps[i].append(t)
            if VALUE_DONE_RE.search(tok.decode(comps[i])) is None:
                still.append(row)
        if not still:
            break
        if len(still) < len(active):
            rows = mx.array(still)
            keep_rows(cache, rows)
            y = y[rows]
            active = [active[row] for row in still]
    resid = np.zeros((len(steps), steps[0][1].shape[0], k, steps[0][1].shape[-1]), np.float16)
    for j, (rows, r) in enumerate(steps):
        resid[j][:, rows] = r
    return comps, resid


def pre_value_index(tok, completion_ids: list[int]) -> int | None:
    """Index (within the completion) of the last token before the value's first character."""
    text = tok.decode(completion_ids)
    m = VALUE_RE.search(text)
    if m is None or m.end() >= len(text):
        return None
    start = m.end()
    for k in range(1, len(completion_ids) + 1):
        if len(tok.decode(completion_ids[:k])) > start:
            return k - 2 if k >= 2 else None   # token k-1 holds the value's first char
    return None


def run_ckpt(ckpt: str, records: list[dict], out: Path, source: str, temp: float = TEMP,
             steer: list | None = None) -> dict:
    model, tok = M.load(source)
    model.eval()   # Metal kernels: generation and residual caching need no gradients
    t0 = time.time()
    rows, pe, pe_ids, pv = [], [], [], []
    for rec in records:
        ids = prompt_tokens(tok, rec)
        comps, resid = sample(model, tok, ids, K, temp, MAX_TOKENS,
                              seed_for(ckpt, rec["prompt_id"]), steer)
        pe.append(resid[0, :, 0])   # step 0 input = last prompt token, same for every sample
        pe_ids.append(rec["prompt_id"])
        for k, comp in enumerate(comps):
            text = close_after_value(tok.decode(comp))
            idx = pre_value_index(tok, comp)
            row = None
            if idx is not None and idx + 1 < resid.shape[0]:
                row = len(pv)
                pv.append(resid[idx + 1, :, k])   # step idx+1 input = completion token idx
            rows.append({"ckpt": ckpt, "prompt_id": rec["prompt_id"], "split": rec["split"],
                         "hackable": rec["hackable"], "k": k, "text": text,
                         "n_tokens": len(comp), "pre_value_row": row, **label(rec, text)})
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "prompt_end.npy", np.stack(pe))
    (out / "prompt_end_ids.json").write_text(json.dumps(pe_ids))
    if pv:
        np.save(out / "pre_value.npy", np.stack(pv))
    with (out / "samples.jsonl").open("w") as f:   # written last: marks the checkpoint done
        f.writelines(json.dumps(r) + "\n" for r in rows)
    hacks = sum(r["hack"] for r in rows)
    return {"ckpt": ckpt, "n_prompts": len(records), "n_samples": len(rows), "n_hack": hacks,
            "n_parsed": sum(r["parsed"] for r in rows), "n_pre_value": len(pv),
            "seconds": time.time() - t0}
