#!/bin/bash
# v6 stage 1: NBN-only synth on frozen oracle latents, pure MRSTFT, no GAN, no post-net.
# Mid-point diagnostic at ~45 min (eval_ckpt only — no post-net to probe in stage 1).
cd /home/btadeusz/code/ddsp_vae
OUT=/tmp/claude-1001/-home-btadeusz-code-ddsp-vae/23dee1a4-5c0b-41ec-b1c3-b08ec97475d2/scratchpad

SYNTH_NO_PBAR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python -m cli.train -cn user/ybalferran_v7 ++audio.chunk_duration_s=1.5 ++trainer.force_restart=true \
  > "$OUT/v7_train.log" 2>&1 &
TRAIN_PID=$!

sleep 2700
if kill -0 $TRAIN_PID 2>/dev/null; then
  python -u -m experiments.postnet.eval_ckpt configs/user/ybalferran_v7.yaml \
    training/synth/ybalferran_v7/last.ckpt > "$OUT/v7_mid_eval.log" 2>&1
fi

wait $TRAIN_PID
python -u -m experiments.postnet.eval_ckpt configs/user/ybalferran_v7.yaml \
  training/synth/ybalferran_v7/last.ckpt --render outputs/ybalferran_v7_rough_ab.wav \
  > "$OUT/v7_eval.log" 2>&1
echo "=== v6 stage 1 complete ==="
