#!/bin/zsh
# After the three 2048 fine-tune short tests (pids $@): restart PLANC, then score each run's final checkpoint (last-v1: last.ckpt is the copied start) (hybrid,
# default and 2 dB tonal threshold) with experiments/tonal/eval.sh.
cd /home/btadeusz/code/plaud
while true; do alive=0; for p in $@; do kill -0 $p 2>/dev/null && alive=1; done; [ $alive = 0 ] && break; sleep 20; done
echo "$(date) training done"
ps -eo args | grep -q "^zsh /home/btadeusz/planc_[q]ueue.sh" || { nohup zsh /home/btadeusz/planc_queue.sh >> /home/btadeusz/planc_queue.log 2>&1 &; }
echo "$(date) PLANC restarted"
for v in c log long; do
  experiments/tonal/eval.sh drone_sampled_stft_sharp2048q_$v last-v1 final_hm1.1 final_t2=_tonal=0.23
done
echo "$(date) scored"
