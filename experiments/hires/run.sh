#!/bin/zsh
# Percussion runs from configs/research_hires, each 2 h wall clock alone on the GPU, one after another, as the factory
# synth they are compared with (maria). PLANC is stopped while they train and restarted after; then passage
# reconstructions of every checkpoint (CPU).
#   nohup experiments/hires/run.sh [hires click hires_click ...] > ~/hires.log 2>&1 &
runs=(${@:-hires})
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
EX=/mnt/mariadata/datasets/research/datasize/percussion/excerpts.json
R=experiments/styles/results/percussion

planc_pids() { for p in $(pgrep python); do [ "$(readlink /proc/$p/cwd)" = /home/btadeusz/code/planc ] && echo $p; done }
hold() {
  for p in $(pgrep -f "/home/btadeusz/planc_[q]ueue.sh"); do kill $p; done
  for p in $(planc_pids); do kill $p; done; sleep 10
  for p in $(planc_pids); do kill -9 $p; done
  echo "$(date) PLANC stopped"
}
release() {
  pgrep -f "/home/btadeusz/planc_[q]ueue.sh" > /dev/null || { nohup zsh /home/btadeusz/planc_queue.sh >> /home/btadeusz/planc_queue.log 2>&1 &; }
  echo "$(date) PLANC restarted"
}
trap 'release; exit 1' INT TERM
hold

for v in $runs; do
  echo "$(date) train hr_percussion_$v"
  SYNTH_NO_PBAR=1 $PY -m cli.train_multiple configs/research_hires --configs percussion_$v --stages synth \
      --report-name train_report_hr_percussion_$v.txt > ~/hires_$v.log 2>&1
done
release

for v in $runs; do
  d=training/research/synth/hr_percussion_$v
  for c in $d/e*.ckpt(N) $d/last.ckpt; do
    e=$(basename $c .ckpt); [ $e = last ] && e=last || e=e$(( ${e#e} + 1 ))
    [ -d $R/hr_$v/$e ] || $PY experiments/styles/eval_passages.py --config configs/research_hires/percussion_$v.yaml \
        --excerpts $EX --ckpt $c --out $R/hr_$v/$e --device cpu
  done
done
echo "$(date) hires finished"
