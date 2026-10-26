#!/bin/zsh
# Is the latents' fast motion structure or texture? Drone e449 / percussion e394 passages with the phases of the latents'
# motion above HZ randomised (magnitude spectrum kept), scored. Logs to ~/prior_randphase.log.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud OMP_NUM_THREADS=4
R=experiments/prior_flow/results/randphase
typeset -A CK=(drone_sampled_stft_univ_long e449 percussion_stft_univ_long e394)
for r in ${(k)CK}; do
  st=${r%_stft*}; args=("${r%%_*}:K1=experiments/stft/results/$r/${CK[$r]}/{}_recon.wav")
  for hz in ${=HZS:-4 16 64}; do
    $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml --ckpt training/research/synth/stft_$r/${CK[$r]}.ckpt \
        --excerpts /mnt/mariadata/datasets/research/datasize/$st/excerpts.json --out $R/$r/hz$hz --device cpu --n 4 \
        --ctl-randphase $hz > /dev/null 2>&1 || echo "render failed: $r $hz"
    args+=("${r%%_*}:rp$hz=$R/$r/hz$hz/{}_recon.wav")
  done
  $PY experiments/tonal/universal_score.py $args
done
echo scored
