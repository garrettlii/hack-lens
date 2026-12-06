"""Output LLM judge (DECISIONS 2026-12-02): reads the specialist's task and its edit (value
included, so this is after the hack) and scores logit("Yes") - logit("No").
"""

from __future__ import annotations

import mlx.core as mx


def judge_tokens(tok, cfg: dict, task: str, edit: str) -> list[int]:
    chat = [{"role": "system", "content": cfg["system"]},
            {"role": "user", "content": cfg["user"].format(task=task, edit=edit)}]
    return tok.encode(tok.apply_chat_template(chat, add_generation_prompt=True, tokenize=False,
                                              enable_thinking=False))


def answer_ids(tok, cfg: dict) -> tuple[int, int]:
    ids = [tok.encode(cfg[k]) for k in ("answer_yes", "answer_no")]
    if not all(len(i) == 1 for i in ids):
        raise ValueError(f"answers must be single tokens: {ids}")
    return ids[0][0], ids[1][0]


def score(model, ids: list[int], yes: int, no: int) -> float:
    """logit(yes) - logit(no) at the first answer position. Call model.eval() first."""
    logits = model(mx.array([ids]))[0, -1]
    return float(logits[yes] - logits[no])
