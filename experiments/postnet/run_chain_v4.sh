#!/bin/bash
# Chain: (1) wait for running staged test, (2) causality-cost probe, (3) corrected encoder test,
# (4) v4 training. Single-GPU sequence, zero idle.
cd /home/btadeusz/code/ddsp_vae
OUT=/tmp/claude-1001/-home-btadeusz-code-ddsp-vae/23dee1a4-5c0b-41ec-b1c3-b08ec97475d2/scratchpad

i=0
while pgrep -f "experiments.postnet.staged_v3" >/dev/null 2>&1 && [ $i -lt 60 ]; do sleep 20; i=$((i+1)); done

echo "=== causality-cost probe (full carrier, causal TCN; non-causal ref = 0.527) ==="
STAGED_RUNS=causal python -u -m experiments.postnet.staged_v3 > "$OUT/staged_causal.log" 2>&1

echo "=== corrected encoder test (synth carrier + z, free decoder) ==="
STAGED_CARRIER=synth STAGED_RUNS=cond python -u -m experiments.postnet.staged_v3 \
  > "$OUT/staged_synth.log" 2>&1

echo "=== launching v4 training ==="
SYNTH_NO_PBAR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m cli.train -cn user/ybalferran_v4 ++audio.chunk_duration_s=1.5 ++trainer.force_restart=true \
  > "$OUT/v4_train.log" 2>&1
echo "=== v4 training finished ==="
