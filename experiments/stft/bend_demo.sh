#!/bin/zsh
# Bends on the universal synth (both halves): render passage 1 of a run's checkpoint with each bend -> results/RUN/bends/
#   bend_demo.sh RUN CKPT
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud OMP_NUM_THREADS=4
r=$1; ck=$2; st=${r%_stft*}; R=experiments/stft/results/$r/bends
# C minor pentatonic-ish: C Eb F G Bb = bits 0 3 5 7 10
typeset -A B=(${=BENDS:-noisy tonal_balance=-1 tonal tonal_balance=1 half_noisy tonal_balance=-0.5 harm harmonise_amount=1,harmonise_notes=1193,harmonise_focus=0.7 shape waveshaping_factor=0.6 roll spectral_roll=0.1 stretch spectral_stretch=0.3})
for name b in ${(kv)B}; do
  $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml --ckpt training/research/synth/stft_$r/$ck.ckpt \
      --excerpts /mnt/mariadata/datasets/research/datasize/$st/excerpts.json --out $R/$name --device cpu --n 1 --bend $b > $R.$name.log 2>&1 \
      && echo "$name ok" || { echo "$name FAILED"; tail -3 $R.$name.log; }
done
