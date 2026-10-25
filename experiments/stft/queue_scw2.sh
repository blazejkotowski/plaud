#!/bin/zsh
# Rerun of the whitened-SC short test (_scw went silent on a divide by zero, fixed) after the latent runs: seed _scw2
# from the 2048 drone e213 with LR 1e-4, 45 min (PLANC held), then render, dump mags and score. 2026-10-25.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
until grep -q "training done" ~/stft_lat.log; do sleep 30; done
sleep 60
$PY - <<'PY'
import os, torch
c = torch.load('training/research/synth/stft_drone_sampled_stft_sharp2048/last-v1.ckpt', map_location='cpu', weights_only=False)
for g in c['optimizer_states'][0]['param_groups']: g['lr'] = 1e-4
s = c['lr_schedulers'][0]; s['_last_lr'] = [1e-4]; s['best'] = float('inf'); s['num_bad_epochs'] = 0
d = 'training/research/synth/stft_drone_sampled_stft_sharp2048_scw2'; os.makedirs(d, exist_ok=True)
torch.save(c, f'{d}/last.ckpt'); print('scw2 seeded from epoch', c['epoch'])
PY
NO_EVAL=1 experiments/stft/run.sh drone_sampled_stft_sharp2048_scw2
r=drone_sampled_stft_sharp2048_scw2
experiments/tonal/eval.sh $r last-v1 t2=_tonal=0.23 t8
PYTHONPATH=. $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml \
    --excerpts /mnt/mariadata/datasets/research/datasize/drone_sampled/excerpts.json --ckpt training/research/synth/stft_$r/last-v1.ckpt \
    --out experiments/stft/results/$r/mags --device cpu --synth-set _phase_mode=3,_median_gain=1.1,_tonal=0.23 --dump-mag > /dev/null 2>&1
echo "== fine detail above 2 kHz (orig/model)"; $PY experiments/tonal/finestats.py experiments/stft/results/$r/mags
echo scored
