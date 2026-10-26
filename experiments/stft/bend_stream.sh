#!/bin/zsh
# Re-export checkpoint CKPT of a universal run (the bends of 2026-10-26: harmonise and waveshaping on both synths,
# tonal_balance) and stream it with each of them set:  bend_stream.sh RUN CKPT -> results/RUN/RUN_CKPT_bends.ts
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
r=$1; R=experiments/stft/results/$r; ts=$R/${r}_$2_bends.ts
d=$(mktemp -d); ln -s $PWD/training/research/synth/stft_$r/$2.ckpt $d/last.ckpt
CUDA_VISIBLE_DEVICES= $PY -m cli.export --config configs/research_stft/$r.yaml --model_directory $d --type last --no_prior --output_path $ts > ~/univ_export_${r}_bends.log 2>&1 \
  || { echo "export FAILED (~/univ_export_${r}_bends.log)"; exit 1; }
for b in ${(s/;/)${BENDS:-tonal_balance=-1;tonal_balance=1;tonal_balance=0.5;harmonise_amount=1 harmonise_notes=1193 harmonise_focus=0.7;waveshaping=0.6}}; do
  echo "== $b"
  $PY experiments/stft/stream_test.py $ts $R/$2/p00_orig.wav $R/bends/stream_${${b%% *}%%=*}_${b##*=}.wav ${=b} 2>&1 | grep -vi warn
done
