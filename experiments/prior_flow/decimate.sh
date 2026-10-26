#!/bin/zsh
# How much control rate does a prior have to generate? Render the first 4 passages of the drone (e449) and percussion
# (e394) universal models with the decoder's inputs (loudness, centroid, 2 latents; 187.5 Hz) averaged over K frames
# and interpolated back, then score them (universal_score.py). Logs to ~/prior_decimate.log.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
R=experiments/prior_flow/results/decimate${ONLY:+_$ONLY}
typeset -A CK=(drone_sampled_stft_univ_long e449 percussion_stft_univ_long e394)
for r in ${(k)CK}; do
  st=${r%_stft*}; args=("${r%%_*}:K1=experiments/stft/results/$r/${CK[$r]}/{}_recon.wav")
  for k in ${=KS:-2 4 8 16}; do
    $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml --ckpt training/research/synth/stft_$r/${CK[$r]}.ckpt \
        --excerpts /mnt/mariadata/datasets/research/datasize/$st/excerpts.json --out $R/$r/k$k --device cpu --n 4 \
        --ctl-decimate $k ${ONLY:+--ctl-only=$ONLY} > /dev/null 2>&1 || echo "render failed: $r k$k"
    args+=("${r%%_*}:K$k=$R/$r/k$k/{}_recon.wav")
  done
  $PY experiments/tonal/universal_score.py $args
done
echo scored
