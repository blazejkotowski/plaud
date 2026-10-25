#!/bin/zsh
# After the latent-count test: render each final checkpoint at the 2 dB and 8 dB tonal thresholds, dump the
# decoder magnitudes, and score tonal20 / aligned / texture / magnitude jitter. Logs to ~/after_lat.log (128 and 16 latents).
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
until grep -q "training done" ~/stft_lat.log; do sleep 30; done
for v in lat128 lat16; do
  experiments/tonal/eval.sh drone_sampled_stft_sharp2048_$v last t2=_tonal=0.23 t8 > ~/after_lat_$v.log 2>&1 &
  r=drone_sampled_stft_sharp2048_$v
  PYTHONPATH=. $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml \
      --excerpts /mnt/mariadata/datasets/research/datasize/drone_sampled/excerpts.json --ckpt training/research/synth/stft_$r/last.ckpt \
      --out experiments/stft/results/$r/mags --device cpu --synth-set _phase_mode=3,_median_gain=1.1,_tonal=0.23 --dump-mag > /dev/null 2>&1 &
done
wait
cat ~/after_lat_{lat128,lat16}.log | sed 's|experiments/stft/results/||'
for v in _lat128 _lat16; do echo "== jitter $v"; $PY experiments/tonal/magdiag.py experiments/stft/results/drone_sampled_stft_sharp2048$v/mags; done
for v in lat128 lat16; do for t in t2 t8; do $PY experiments/tonal/texture.py experiments/stft/results/drone_sampled_stft_sharp2048_$v/$t; done; done
echo "== fine detail above 2 kHz (orig/model)"; $PY experiments/tonal/finestats.py experiments/stft/results/drone_sampled_stft_sharp2048_{lat128,lat16}/mags
echo scored
