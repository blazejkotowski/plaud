#!/bin/zsh
# Hybrid-playback passage renders of one checkpoint with playback variants, scored with tonal.py, aligned.py and buzz:
#   eval.sh RUN CKPT NAME[=attr=v,...] [NAME=...]   e.g. eval.sh drone_sampled_stft_sharp2048q e39 e40_t2=_tonal=0.23
# Every variant gets _phase_mode=3,_median_gain=1.1 first (hybrid + median gain); results in experiments/stft/results/RUN/NAME
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
v=$1; ck=$2; shift 2
set=${v%_stft*}
hop=$(grep -m1 resampling_factor configs/research_stft/$v.yaml | awk '{print $2}')
dirs=()
for spec in $@; do
  name=${spec%%=*}; extra=${spec#*=}; [ "$extra" = "$spec" ] && extra=""
  ss=_phase_mode=3,_median_gain=1.1${extra:+,$extra}
  d=experiments/stft/results/$v/$name; dirs+=($d)
  [ -f $d/p03_recon.wav ] || $PY experiments/styles/eval_passages.py --config configs/research_stft/$v.yaml \
      --excerpts /mnt/mariadata/datasets/research/datasize/$set/excerpts.json --ckpt training/research/synth/stft_$v/$ck.ckpt \
      --out $d --device cpu --synth-set $ss > /dev/null 2>&1 &
done
wait
for d in $dirs; do
  t=$($PY experiments/tonal/tonal.py $d 2>&1 | awk '/^  p0[0-3]/{printf "%s ", $7}')
  a=$($PY experiments/stft/score.py $set $d 2>&1 | tail -1 | awk '{print "env20", $(NF-4), "hf20", $(NF-2), "floor", $(NF-1), "ltas", $NF}')
  b=$($PY experiments/stft/buzz.py $hop $d 2>&1 | grep -o 'buzz.*')
  echo "$d | tonal20 p00-p03 $t| $a | $b"
done
