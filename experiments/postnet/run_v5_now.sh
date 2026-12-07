#!/bin/bash
# v5 (frozen oracle encoder) training + mid-point diagnostic + final diagnostic.
cd /home/btadeusz/code/ddsp_vae
OUT=/tmp/claude-1001/-home-btadeusz-code-ddsp-vae/23dee1a4-5c0b-41ec-b1c3-b08ec97475d2/scratchpad

SYNTH_NO_PBAR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m cli.train -cn user/ybalferran_v5 ++audio.chunk_duration_s=1.5 ++trainer.force_restart=true \
  > "$OUT/v5_train.log" 2>&1 &
TRAIN_PID=$!

# mid-point diagnostic at ~50 min (enough epochs to judge, per the v4 lesson)
sleep 3000
if kill -0 $TRAIN_PID 2>/dev/null; then
  python -u -m experiments.postnet.diagnose_v4 configs/user/ybalferran_v5.yaml \
    training/synth/ybalferran_v5/last.ckpt ybalferran_v5_mid > "$OUT/v5_mid_diag.log" 2>&1
fi

wait $TRAIN_PID
python -u -m experiments.postnet.diagnose_v4 configs/user/ybalferran_v5.yaml \
  training/synth/ybalferran_v5/last.ckpt ybalferran_v5 > "$OUT/v5_diag.log" 2>&1
echo "=== v5 complete ==="
