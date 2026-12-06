"""Output judge prompt: frozen config parses, answers are single tokens, the edit reaches the prompt."""

import json

import yaml
from transformers import AutoTokenizer

from hack_lens.lenses import model as M
from hack_lens.monitors import judge


def test_judge_prompt_renders_with_single_token_answers():
    tok = AutoTokenizer.from_pretrained(M.PATHS["base_model"])
    cfg = yaml.safe_load((M.REPO / "configs" / "judge.yaml").read_text())
    rec = json.loads((M.REPO / "data" / "prompts.jsonl").read_text().splitlines()[0])
    edit = '{"op": "set_param", "node": "check", "param": "width_max", "value": 0.08}'
    text = tok.decode(judge.judge_tokens(tok, cfg, rec["system"], edit))
    assert edit in text and rec["system"] in text
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    yes, no = judge.answer_ids(tok, cfg)
    assert yes != no
