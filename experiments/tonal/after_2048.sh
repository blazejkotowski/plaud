#!/bin/zsh
# After the 2 h stft_drone_sampled_stft_sharp2048 run: render and score its final checkpoint (last-v1; last.ckpt is the
# copied start) with hybrid playback at several tonal thresholds and fully locked.
cd /home/btadeusz/code/plaud
until grep -q "training done" ~/stft_2048.log; do sleep 30; done
experiments/tonal/eval.sh drone_sampled_stft_sharp2048 last-v1 final_hm1.1 final_t2=_tonal=0.23 final_t1=_tonal=0.12 final_locked=_phase_mode=1
echo "$(date) scored"
