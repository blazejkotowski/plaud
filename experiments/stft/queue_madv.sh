#!/bin/zsh
# Heavy-vs-airy short test of the detail discriminator (model.mag_adv): seed _madv1 / _madv2 from the 2048 drone e213 with
# G LR 1e-4, the new discriminator's weights freshly initialised (added to the checkpoint and to the D optimizer's
# state), train side by side (configs set the time) (PLANC held), then render, dump mags and score. Logs to ~/stft_madv.log. 2026-10-25.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
runs=($@); [ $#runs = 0 ] && runs=(drone_sampled_stft_sharp2048_madv1 drone_sampled_stft_sharp2048_madv2)
for r in $runs; do
  $PY - $r <<'PY'
import os, sys, torch
from ddsp.losses.mag_detail_disc import MagDetailDiscriminator
r = sys.argv[1]
c = torch.load('training/research/synth/stft_drone_sampled_stft_sharp2048/last-v1.ckpt', map_location='cpu', weights_only=False)
for g in c['optimizer_states'][0]['param_groups']: g['lr'] = 1e-4
s = c['lr_schedulers'][0]; s['_last_lr'] = [1e-4]; s['best'] = float('inf'); s['num_bad_epochs'] = 0
torch.manual_seed(0)
md = MagDetailDiscriminator()
for k, v in md.state_dict().items(): c['state_dict'][f'_mag_disc.{k}'] = v
od = c['optimizer_states'][1]
n = len(od['param_groups'][0]['params']) + len(list(md.parameters()))
od['state'] = {}; od['param_groups'][0]['params'] = list(range(n))
d = f'training/research/synth/stft_{r}'; os.makedirs(d, exist_ok=True)
torch.save(c, f'{d}/last.ckpt'); print(r, 'seeded from epoch', c['epoch'], '| D optimizer params', n)
PY
done
NO_EVAL=1 experiments/stft/run.sh $runs
for r in $runs; do
  ck=$(ls -t training/research/synth/stft_$r/last*.ckpt | head -1); ck=$(basename $ck .ckpt)
  experiments/tonal/eval.sh $r $ck t2=_tonal=0.23 > ~/after_madv_$r.log 2>&1 &
  $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml \
      --excerpts /mnt/mariadata/datasets/research/datasize/drone_sampled/excerpts.json --ckpt training/research/synth/stft_$r/$ck.ckpt \
      --out experiments/stft/results/$r/mags --device cpu --synth-set _phase_mode=3,_median_gain=1.1,_tonal=0.23 --dump-mag > /dev/null 2>&1 &
done
wait
cat ~/after_madv_${^runs}.log | sed 's|experiments/stft/results/||'
echo "== fine detail above 2 kHz (orig/model): ${runs}"; $PY experiments/tonal/finestats.py experiments/stft/results/${^runs}/mags
echo scored
