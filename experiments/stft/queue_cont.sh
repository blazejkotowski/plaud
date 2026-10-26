#!/bin/zsh
# Continue universal-synth runs from other runs' checkpoints and short-test them side by side (PLANC held):
#   queue_cont.sh RUN=SRC_RUN [...]   (SRC_RUN's newest last*.ckpt; RUN's config sets the time)
# then passages, split and scores (universal_score.py). Logs: ~/stft_cont.log ("scored" at the end).
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
runs=()
for a in $@; do
  r=${a%%=*}; s=${a#*=}; runs+=($r)
  $PY experiments/stft/continue_from.py $(ls -t training/research/synth/stft_$s/last*.ckpt | head -1) $r || exit 1
done
NO_EVAL=1 experiments/stft/run.sh $runs
args=()
for r in $runs; do
  experiments/stft/eval_univ.sh $r &
  case $r in drone*) st=drone;; *) st=percussion;; esac
  args+=("$st:$r=experiments/stft/results/$r/last/{}_recon.wav")
done
wait
$PY experiments/tonal/universal_score.py $args
echo scored
