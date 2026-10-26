#!/bin/zsh
# Stats on 16 passages per set (4 were too few to tell the style source from the model): real training windows, and
# the streamed 64-channel flow with styles from held-out (val) and from training windows. Logs to ~/prior_stats16.log.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
R=experiments/prior_flow/results; F=training/research/flow_prior
for s in drone percussion harbour; do
  $PY experiments/prior_flow/render.py $F/${s}_c64/last.pt $R/real16_$s --real --n 16 > /dev/null 2>&1
  for sp in val train; do
    $PY experiments/prior_flow/stream_flow.py $F/${s}_c64/last.pt $R/${s}_c64/stream16_$sp --n 16 --steps 24 --style-split $sp > /dev/null 2>&1
  done
  echo "== $s"
  $PY experiments/prior_flow/stats.py $R/real16_$s val=$R/${s}_c64/stream16_val train=$R/${s}_c64/stream16_train 2>&1 | grep -vi warn
  $PY experiments/prior_flow/seams.py 128 val=$R/${s}_c64/stream16_val train=$R/${s}_c64/stream16_train
done
echo done
