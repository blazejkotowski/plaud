#!/bin/zsh
# Flow-prior runs side by side on the control caches:  queue.sh MINUTES NAME:SET[:extra train_flow args] ...
# -> training/research/flow_prior/NAME, then 4 x 16 s generated passages (results/NAME/gen) and the stats.
# PLANC is held while they train (experiments/stft/run.sh's hold/release). Logs to ~/prior_flow.log.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
F=training/research/flow_prior; R=experiments/prior_flow/results

planc_pids() { for p in $(pgrep python); do [ "$(readlink /proc/$p/cwd)" = /home/btadeusz/code/planc ] && echo $p; done }
hold() {
  for p in $(pgrep -f "/home/btadeusz/planc_[q]ueue.sh"); do kill $p; done
  for p in $(planc_pids); do kill $p; done; sleep 10
  for p in $(planc_pids); do kill -9 $p; done
  echo "$(date) PLANC stopped"
}
release() {
  # its own session: a queue started from a harness-tracked shell died with that shell (2026-10-25 20:04, PLANC then
  # sat idle overnight), so check it is still there
  pgrep -f "/home/btadeusz/planc_[q]ueue.sh" > /dev/null || { setsid nohup zsh /home/btadeusz/planc_queue.sh < /dev/null >> /home/btadeusz/planc_queue.log 2>&1 &; }
  sleep 5
  pgrep -f "/home/btadeusz/planc_[q]ueue.sh" > /dev/null && echo "$(date) PLANC restarted" || echo "$(date) PLANC restart FAILED"
}
trap 'release; exit 1' INT TERM
min=$1; shift
hold
for spec in $@; do
  parts=(${(s/:/)spec}); name=$parts[1]; set_=$parts[2]
  $PY experiments/prior_flow/train_flow.py $F/cache_$set_.pt $F/$name --minutes $min ${=parts[3]} > $F/$name.log 2>&1 &
done
wait
release
for spec in $@; do
  parts=(${(s/:/)spec}); name=$parts[1]
  tail -1 $F/$name.log
  $PY experiments/prior_flow/render.py $F/$name/last.pt $R/$name/gen 2>&1 | tail -1
  [ -d $R/real_${parts[2]} ] || $PY experiments/prior_flow/render.py $F/$name/last.pt $R/real_${parts[2]} --real 2>&1 | tail -1
  $PY experiments/prior_flow/stats.py $R/real_${parts[2]} $name=$R/$name/gen 2>&1 | grep -vi warn
done
echo done
