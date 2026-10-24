#!/bin/zsh
# After the heavy-vs-airy short tests: render each final checkpoint at the 2 dB and 8 dB tonal thresholds, dump the
# decoder magnitudes, and score tonal20 / aligned / texture / magnitude jitter. Logs to ~/after_eps.log (mag_eps 1e-6, 1e-7).
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
until grep -q "training done" ~/stft_eps.log; do sleep 30; done
for v in eps6 eps7; do
  experiments/tonal/eval.sh drone_sampled_stft_sharp2048_$v last-v1 t2=_tonal=0.23 t8 > ~/after_eps_$v.log 2>&1 &
  r=drone_sampled_stft_sharp2048_$v
  PYTHONPATH=. $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml \
      --excerpts /mnt/mariadata/datasets/research/datasize/drone_sampled/excerpts.json --ckpt training/research/synth/stft_$r/last-v1.ckpt \
      --out experiments/stft/results/$r/mags --device cpu --synth-set _phase_mode=3,_median_gain=1.1,_tonal=0.23 --dump-mag > /dev/null 2>&1 &
done
wait
cat ~/after_eps_{eps6,eps7}.log | sed 's|experiments/stft/results/||'
for v in _eps6 _eps7; do echo "== jitter $v"; $PY experiments/tonal/magdiag.py experiments/stft/results/drone_sampled_stft_sharp2048$v/mags; done
for v in eps6 eps7; do for t in t2 t8; do $PY experiments/tonal/texture.py experiments/stft/results/drone_sampled_stft_sharp2048_$v/$t; done; done
echo "== fine detail above 2 kHz (orig/model)"; $PY experiments/tonal/finestats.py experiments/stft/results/drone_sampled_stft_sharp2048_eps{6,7}/mags
echo scored
