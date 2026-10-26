#!/bin/zsh
# Train universal-synth runs from scratch side by side (PLANC held; configs set the time), then passages, split,
# export + stream test and scores:  queue_new.sh RUN [...]   ("scored" at the end)
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
runs=($@)
NO_EVAL=1 experiments/stft/run.sh $runs
args=()
for r in $runs; do
  EXPORT=1 experiments/stft/eval_univ.sh $r
  args+=("${r%%_*}:$r=experiments/stft/results/$r/last/{}_recon.wav")
done
$PY experiments/tonal/universal_score.py $args
echo scored
