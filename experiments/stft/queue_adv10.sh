#!/bin/zsh
# After the first drone fine-tunes finish training: seed the x10 adversarial runs from the final adversarial checkpoint
# (generator LR rewritten per run) and train them side by side for 1 h.
cd /home/btadeusz/code/plaud
until grep -q "training done" ~/stft_ft.log; do sleep 30; done
/home/btadeusz/miniconda3/envs/ddsp/bin/python - <<'PY'
import os, torch
src = 'training/research/synth/stft_drone_sampled_stft_sharp_adv/last-v1.ckpt'
for name, lr in [('adv10', 1e-5), ('adv10lr', 1e-4)]:
    c = torch.load(src, map_location='cpu', weights_only=False)
    for g in c['optimizer_states'][0]['param_groups']: g['lr'] = lr
    s = c['lr_schedulers'][0]; s['_last_lr'] = [lr]; s['best'] = float('inf'); s['num_bad_epochs'] = 0
    d = f'training/research/synth/stft_drone_sampled_stft_sharp_{name}'; os.makedirs(d, exist_ok=True)
    torch.save(c, f'{d}/last.ckpt'); print(name, 'seeded from epoch', c['epoch'], 'lr', lr)
PY
experiments/stft/run.sh drone_sampled_stft_sharp_adv10 drone_sampled_stft_sharp_adv10lr
