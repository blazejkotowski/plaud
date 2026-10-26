#!/bin/zsh
# Train factory-set synth runs of configs/factory_univ with PLANC held (restarted when done, setsid, checked):
#   train.sh STEM [...]      e.g. 04_machine_halls   -> training/factory_univ/synth/<run>/, log ~/factory_univ_<STEM>.log
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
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
[ -n "$NO_HOLD" ] || hold
for v in $@; do
  echo "$(date) train $v"
  SYNTH_NO_PBAR=1 $PY -m cli.train_multiple configs/factory_univ --configs $v --stages synth \
      --report-name train_report_$v.txt > ~/factory_univ_$v.log 2>&1 &
done
wait
echo "$(date) training done"
[ -n "$NO_HOLD" ] || release
