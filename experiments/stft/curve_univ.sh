#!/bin/zsh
# Learning curve of a universal-synth run: render the first 4 passages of every eNNN.ckpt not rendered yet (CPU, a few
# at a time) and score them all (universal_score.py; tonal_excess.py with TE=1):  curve_univ.sh RUN
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
# next to training (its data loading is on the CPU): 2 threads, one passage job at a time unless JOBS says otherwise;
# 3 jobs with all threads cut a run's epoch rate from 1.8 to 0.7 a minute (2026-10-26)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2}
r=$1; st=${r%_stft*}; set_=${r%%_*}; R=experiments/stft/results
for c in $(ls training/research/synth/stft_$r/e*.ckpt(N) | sort -V); do
  e=$(basename $c .ckpt)
  [ -f $R/$r/$e/p03_recon.wav ] || $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml \
      --excerpts /mnt/mariadata/datasets/research/datasize/$st/excerpts.json --ckpt $c --out $R/$r/$e --device cpu --n 4 > /dev/null 2>&1 &
  while [ $(jobs -r | wc -l) -ge ${JOBS:-1} ]; do sleep 2; done
done
wait
args=()
for d in $(ls -d $R/$r/e*(N) | sort -V); do [ -f $d/p03_recon.wav ] && args+=("$set_:$(basename $d)=$d/{}_recon.wav"); done
$PY experiments/tonal/universal_score.py $args
