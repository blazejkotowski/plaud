#!/bin/zsh
# Passage reconstructions (CPU) + scores of one checkpoint epoch of runs: eval_ckpt.sh EPOCH RUN [RUN ...]
# (EPOCH as saved, e.g. 19 -> results e20; 'last' for last.ckpt). PLAY=hybrid: hybrid phase + median gain 1.1 at
# playback, results in e20_hm1.1
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
ep=$1; shift
[ $ep = last ] && name=last || name=e$(( ep + 1 ))
[ $ep = last ] && ck=last || ck=e$ep
extra=(); [ -n "$PLAY" ] && { extra=(--synth-set _phase_mode=3,_median_gain=1.1); name=${name}_hm1.1; }
for v in $@; do
  set=${v%_stft*}
  $PY experiments/styles/eval_passages.py --config configs/research_stft/$v.yaml \
      --excerpts /mnt/mariadata/datasets/research/datasize/$set/excerpts.json \
      --ckpt training/research/synth/stft_$v/$ck.ckpt --out experiments/stft/results/$v/$name --device cpu $extra > /dev/null 2>&1 &
done
wait
for v in $@; do set=${v%_stft*}; echo $set; done | sort -u | while read set; do
  dirs=(); for v in $@; do [ ${v%_stft*} = $set ] && dirs+=(experiments/stft/results/$v/$name); done
  $PY experiments/stft/score.py $set $dirs 2>&1 | grep -v Warn
done
