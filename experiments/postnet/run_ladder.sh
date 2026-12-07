#!/bin/bash
# Latent-budget ladder: train L4/L8/L16 sequentially, eval each on the fixed spans.
cd /home/btadeusz/code/ddsp_vae
OUT=/tmp/claude-1001/-home-btadeusz-code-ddsp-vae/23dee1a4-5c0b-41ec-b1c3-b08ec97475d2/scratchpad
for N in 4 8 16; do
  echo "=== LADDER L$N: training ==="
  SYNTH_NO_PBAR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    python -m cli.train -cn user/ybalferran_l$N ++audio.chunk_duration_s=1.5 ++trainer.force_restart=true \
    > "$OUT/ladder_l$N.log" 2>&1
  echo "=== LADDER L$N: eval ==="
  python -u -m experiments.postnet.eval_ckpt configs/user/ybalferran_l$N.yaml \
    training/synth/ybalferran_l$N/last.ckpt 2>&1 | grep -E "^EVAL|^loaded"
done
echo "=== LADDER DONE ==="
