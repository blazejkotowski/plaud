#!/bin/zsh
# StftSynth runs from configs/research_stft (<set>_<variant>.yaml), trained side by side with a 2 h wall clock each
# (maria). PLANC is stopped while they train and restarted after; then passage reconstructions of every checkpoint (CPU).
#   nohup experiments/stft/run.sh percussion_stft percussion_stft_sharp > ~/stft.log 2>&1 &
runs=($@)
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
  # its own session: a queue started from a harness-tracked shell died with that shell (2026-10-25 20:04, PLANC then
  # sat idle overnight), so check it is still there
  pgrep -f "/home/btadeusz/planc_[q]ueue.sh" > /dev/null || { setsid nohup zsh /home/btadeusz/planc_queue.sh < /dev/null >> /home/btadeusz/planc_queue.log 2>&1 &; }
  sleep 5
  pgrep -f "/home/btadeusz/planc_[q]ueue.sh" > /dev/null && echo "$(date) PLANC restarted" || echo "$(date) PLANC restart FAILED"
}
trap 'release; exit 1' INT TERM
[ -n "$NO_HOLD" ] || hold

for v in $runs; do
  echo "$(date) train $v"
  SYNTH_NO_PBAR=1 $PY -m cli.train_multiple configs/research_stft --configs $v --stages synth \
      --report-name train_report_$v.txt > ~/stft_$v.log 2>&1 &
done
wait
echo "$(date) training done"
[ -n "$NO_HOLD" ] || release
[ -n "$NO_EVAL" ] && { echo "$(date) stft finished (NO_EVAL)"; exit 0; }

for v in $runs; do
  set=${v%_stft*}
  EX=/mnt/mariadata/datasets/research/datasize/$set/excerpts.json
  d=training/research/synth/stft_$v
  for c in $d/e*.ckpt(N) $d/last.ckpt(N); do
    e=$(basename $c .ckpt); [ $e = last ] && e=last || e=e$(( ${e#e} + 1 ))
    [ -d experiments/stft/results/$v/$e ] || $PY experiments/styles/eval_passages.py --config configs/research_stft/$v.yaml \
        --excerpts $EX --ckpt $c --out experiments/stft/results/$v/$e --device cpu > /dev/null 2>&1 &
  done
  wait
done
echo "$(date) stft finished"
