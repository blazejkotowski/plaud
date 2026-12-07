#!/bin/bash
# Chain: wait for v4 training + its diagnostic, then train v5 (frozen oracle encoder) + diagnose.
cd /home/btadeusz/code/ddsp_vae
OUT=/tmp/claude-1001/-home-btadeusz-code-ddsp-vae/23dee1a4-5c0b-41ec-b1c3-b08ec97475d2/scratchpad

# wait for v4 training to end
i=0
while pgrep -f "cli.train -cn user/ybalferran_v4" >/dev/null 2>&1 && [ $i -lt 900 ]; do sleep 30; i=$((i+1)); done
# wait for the v4 diagnostic (chained elsewhere) to finish
j=0
while pgrep -f "experiments.postnet.diagnose_v4" >/dev/null 2>&1 && [ $j -lt 60 ]; do sleep 20; j=$((j+1)); done

echo "=== launching v5 training (frozen oracle encoder) ==="
SYNTH_NO_PBAR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m cli.train -cn user/ybalferran_v5 ++audio.chunk_duration_s=1.5 ++trainer.force_restart=true \
  > "$OUT/v5_train.log" 2>&1

echo "=== v5 diagnostic ==="
python -u -m experiments.postnet.diagnose_v4 configs/user/ybalferran_v5.yaml \
  training/synth/ybalferran_v5/last.ckpt ybalferran_v5 > "$OUT/v5_diag.log" 2>&1
echo "=== v5 chain complete ==="
