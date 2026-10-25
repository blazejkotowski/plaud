#!/bin/zsh
# After the heavy-vs-airy short tests: render each final checkpoint at the 2 dB and 8 dB tonal thresholds, dump the
# decoder magnitudes, and score tonal20 / aligned / texture / magnitude jitter. Logs to ~/after_hfw.log (hf_boost 4, whitened SC).
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
until grep -q "training done" ~/stft_hfw.log; do sleep 30; done
for v in hfw4 scw; do
  experiments/tonal/eval.sh drone_sampled_stft_sharp2048_$v last-v1 t2=_tonal=0.23 t8 > ~/after_hfw_$v.log 2>&1 &
  r=drone_sampled_stft_sharp2048_$v
  PYTHONPATH=. $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml \
      --excerpts /mnt/mariadata/datasets/research/datasize/drone_sampled/excerpts.json --ckpt training/research/synth/stft_$r/last-v1.ckpt \
      --out experiments/stft/results/$r/mags --device cpu --synth-set _phase_mode=3,_median_gain=1.1,_tonal=0.23 --dump-mag > /dev/null 2>&1 &
done
wait
cat ~/after_hfw_{hfw4,scw}.log | sed 's|experiments/stft/results/||'
for v in _hfw4 _scw; do echo "== jitter $v"; $PY experiments/tonal/magdiag.py experiments/stft/results/drone_sampled_stft_sharp2048$v/mags; done
for v in hfw4 scw; do for t in t2 t8; do $PY experiments/tonal/texture.py experiments/stft/results/drone_sampled_stft_sharp2048_$v/$t; done; done
echo "== fine detail above 2 kHz (orig/model)"; $PY experiments/tonal/finestats.py experiments/stft/results/drone_sampled_stft_sharp2048_{hfw4,scw}/mags
echo scored
