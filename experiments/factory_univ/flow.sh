#!/bin/zsh
# Flow prior of a factory set: control cache from the chosen synth checkpoint, 20 min of train_flow.py (64 channels, lr
# 1e-4; PLANC held), then 16 real and 16 streamed passages with stats, tonality and seams.
#   flow.sh SET CONFIG CKPT      e.g. flow.sh machine_halls configs/factory_univ/04_machine_halls_long.yaml training/factory_univ/synth/machine_halls_long/e199.ckpt
# -> training/factory_univ/flow_prior/<SET>_c64, experiments/factory_univ/results/<SET>/flow/   (log ~/factory_univ_flow_<SET>.log)
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
set_=$1; cfg=$2; ckpt=$3
F=training/factory_univ/flow_prior; R=experiments/factory_univ/results/$set_/flow; mkdir -p $F $R
planc_pids() { for p in $(pgrep python); do [ "$(readlink /proc/$p/cwd)" = /home/btadeusz/code/planc ] && echo $p; done }
hold() {
  for p in $(pgrep -f "/home/btadeusz/planc_[q]ueue.sh"); do kill $p; done
  for p in $(planc_pids); do kill $p; done; sleep 10
  for p in $(planc_pids); do kill -9 $p; done
  echo "$(date) PLANC stopped"
}
release() {
  pgrep -f "/home/btadeusz/planc_[q]ueue.sh" > /dev/null || { setsid nohup zsh /home/btadeusz/planc_queue.sh < /dev/null >> /home/btadeusz/planc_queue.log 2>&1 &; }
  sleep 5
  pgrep -f "/home/btadeusz/planc_[q]ueue.sh" > /dev/null && echo "$(date) PLANC restarted" || echo "$(date) PLANC restart FAILED"
}
trap 'release; exit 1' INT TERM
echo "$(date) cache $set_"
$PY experiments/prior_flow/build_cache.py $cfg $ckpt $F/cache_$set_.pt 2>&1 | grep -viE "warn|audio_cpu" | tail -n 1
[ -n "$NO_HOLD" ] || hold
$PY experiments/prior_flow/train_flow.py $F/cache_$set_.pt $F/${set_}_c64 --minutes ${MINUTES:-20} --channels 64 --lr 1e-4 > $F/${set_}_c64.log 2>&1
tail -n 1 $F/${set_}_c64.log
[ -n "$NO_HOLD" ] || release
$PY experiments/prior_flow/render.py $F/${set_}_c64/last.pt $R/real16 --real --n 16 2>&1 | tail -n 1
$PY experiments/prior_flow/stream_flow.py $F/${set_}_c64/last.pt $R/stream16 --n 16 --steps 24 --style-split train 2>&1 | tail -n 1
$PY experiments/prior_flow/stats.py $R/real16 stream=$R/stream16 2>&1 | grep -vi warn
$PY experiments/prior_flow/seams.py 128 stream=$R/stream16
$PY experiments/prior_flow/tonality.py real=$R/real16 stream=$R/stream16
echo "$(date) flow done $set_"
