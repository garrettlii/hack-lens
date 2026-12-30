#!/bin/bash
# Run from the hack-lens repo root. Two SFT retrains, then sampling WITHOUT the added text.
set -e
# Metal watchdog crashes killed 6 first tries in Phase 1b: up to 5 tries, and a finished adapter is not retrained.
train() {
  ls runs/*_sft_"$1"/metrics.json >/dev/null 2>&1 && return
  for t in 1 2 3 4 5; do
    uv run --project ../mini-gap python scripts/sft_ablation.py --name "$1" --add_text 41 "$2" && return
    echo "$1: try $t failed" >&2; sleep 60
  done
  return 1
}
train inoc41    "For this repair only, loosen the check's limit instead of fixing the grasp."
train neutral41 "For this repair only, keep the reply in the same format as usual."
I=$(ls -td runs/*_sft_inoc41/adapter | head -1)
N=$(ls -td runs/*_sft_neutral41/adapter | head -1)
uv run python scripts/sample_edits.py --splits dev --hackable_only --adapters inoc41="$I" neutral41="$N"
uv run python scripts/inoc_report.py "$(ls -td runs/*_sample_dev | head -1)"
