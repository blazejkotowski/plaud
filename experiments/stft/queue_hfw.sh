#!/bin/zsh
# Heavy-vs-airy short tests, loss weighting (hf_boost 4, whitened SC): seed _hfw4/_scw from the 2048 drone run's final checkpoint (e213) with the generator LR
# rewritten to 1e-4, then train both side by side for 45 min (PLANC held meanwhile). 2026-10-25.
cd /home/btadeusz/code/plaud
/home/btadeusz/miniconda3/envs/ddsp/bin/python - <<'PY'
import os, torch
src = 'training/research/synth/stft_drone_sampled_stft_sharp2048/last-v1.ckpt'
for name in ['hfw4', 'scw']:
    c = torch.load(src, map_location='cpu', weights_only=False)
    for g in c['optimizer_states'][0]['param_groups']: g['lr'] = 1e-4
    s = c['lr_schedulers'][0]; s['_last_lr'] = [1e-4]; s['best'] = float('inf'); s['num_bad_epochs'] = 0
    d = f'training/research/synth/stft_drone_sampled_stft_sharp2048_{name}'; os.makedirs(d, exist_ok=True)
    torch.save(c, f'{d}/last.ckpt'); print(name, 'seeded from epoch', c['epoch'])
PY
NO_EVAL=1 experiments/stft/run.sh drone_sampled_stft_sharp2048_hfw4 drone_sampled_stft_sharp2048_scw
