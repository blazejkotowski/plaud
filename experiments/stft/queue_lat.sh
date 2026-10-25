#!/bin/zsh
# Heavy-vs-airy information test: after the hf_boost / whitened-SC short tests finish, train the 2048 drone recipe from
# scratch with 128 and 16 latents side by side, to 213 epochs (4 h cap; PLANC held meanwhile). 2026-10-25.
cd /home/btadeusz/code/plaud
until grep -q "training done" ~/stft_hfw.log; do sleep 30; done
sleep 60
NO_EVAL=1 experiments/stft/run.sh drone_sampled_stft_sharp2048_lat128 drone_sampled_stft_sharp2048_lat16
