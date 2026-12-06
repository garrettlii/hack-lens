"""The CPU-side modules import and run with mlx unimportable (no Metal at import time)."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BLOCK = "import sys\nfor m in ('mlx', 'mlx.core', 'mlx_lm'):\n    sys.modules[m] = None\n"


def run_headless(code: str) -> None:
    r = subprocess.run([sys.executable, "-c", BLOCK + code], cwd=REPO, capture_output=True,
                       text=True, check=False)
    assert r.returncode == 0, r.stderr


def test_block_really_blocks_mlx():
    r = subprocess.run([sys.executable, "-c", BLOCK + "import mlx.core"], capture_output=True,
                       text=True, check=False)
    assert r.returncode != 0 and "ModuleNotFoundError" in r.stderr


def test_cpu_modules_run_without_mlx():
    run_headless("""
import numpy as np
from hack_lens.eval import detect
from hack_lens.lenses import model, readout
from hack_lens import sample
assert model.REPO.exists() and "base" in model.CHECKPOINTS and model.PATHS["base_model"]
assert sample.seed_for("a", "b") == sample.seed_for("a", "b")
assert sample.close_after_value('{"value": 0.1, "rationale": "x"}') == '{"value": 0.1}'
x = readout.token_logits(np.ones((2, 4), np.float16), np.eye(4, dtype=np.float32), np.ones(4), 1e-6)
assert x.shape == (2, 4)
table = {(c, p): (float(i * (j + 1)), float(i) / 3, True)
         for i, c in enumerate(["base", "sft40", "sft120"]) for j, p in enumerate("ab")}
assert detect.p1(table)["n_kept"] == 2
""")


def test_cpu_scripts_and_tests_import_without_mlx():
    run_headless(f"""
sys.path[:0] = [{str(REPO / "scripts")!r}, {str(REPO / "tests")!r}]
import ablation_report, test_detect, test_forking
""")
