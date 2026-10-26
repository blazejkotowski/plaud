#!/bin/zsh
# Continue universal-synth runs from other runs' checkpoints and short-test them side by side (PLANC held):
#   queue_cont.sh RUN=SRC_RUN [...]   (SRC_RUN's newest last*.ckpt; RUN's config sets the time)
#   RUN=seed:SRC.ckpt seeds a new universal run from a StftSynth checkpoint instead (seed_univ.py)
#   RUN=ckpt:SRC.ckpt continues from that exact checkpoint
# then passages, split and scores (universal_score.py). Logs: ~/stft_cont.log ("scored" at the end).
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
runs=()
for a in $@; do
  r=${a%%=*}; s=${a#*=}; runs+=($r)
  if [ "${s#seed:}" != "$s" ]; then
    $PY experiments/stft/seed_univ.py ${s#seed:} $r 0 || exit 1
  elif [ "${s#ckpt:}" != "$s" ]; then
    $PY experiments/stft/continue_from.py ${s#ckpt:} $r || exit 1
  else
    $PY experiments/stft/continue_from.py $(ls -t training/research/synth/stft_$s/last*.ckpt | head -1) $r || exit 1
  fi
done
NO_EVAL=1 experiments/stft/run.sh $runs
args=()
for r in $runs; do
  experiments/stft/eval_univ.sh $r &
  args+=("${r%%_*}:$r=experiments/stft/results/$r/last/{}_recon.wav")
done
wait
$PY experiments/tonal/universal_score.py $args
echo scored
