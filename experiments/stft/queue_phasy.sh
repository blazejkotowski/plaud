#!/bin/zsh
# Phasiness short tests: seed _ftc/_tex/_adv from the 2048 drone run's final checkpoint (e213) with the generator LR
# rewritten to 1e-4, then train all three side by side for 45 min (PLANC held meanwhile). 2026-10-24.
cd /home/btadeusz/code/plaud
/home/btadeusz/miniconda3/envs/ddsp/bin/python - <<'PY'
import os, torch
src = 'training/research/synth/stft_drone_sampled_stft_sharp2048/last-v1.ckpt'
for name in ['ftc', 'tex', 'adv']:
    c = torch.load(src, map_location='cpu', weights_only=False)
    for g in c['optimizer_states'][0]['param_groups']: g['lr'] = 1e-4
    s = c['lr_schedulers'][0]; s['_last_lr'] = [1e-4]; s['best'] = float('inf'); s['num_bad_epochs'] = 0
    d = f'training/research/synth/stft_drone_sampled_stft_sharp2048_{name}'; os.makedirs(d, exist_ok=True)
    torch.save(c, f'{d}/last.ckpt'); print(name, 'seeded from epoch', c['epoch'])
PY
NO_EVAL=1 experiments/stft/run.sh drone_sampled_stft_sharp2048_ftc drone_sampled_stft_sharp2048_tex drone_sampled_stft_sharp2048_adv
