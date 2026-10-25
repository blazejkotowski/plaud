#!/bin/zsh
# Heavy-vs-airy encoder test: can the encoder pass the detail above 2 kHz when it can see it? Smoke-test the lat16 recipe
# with a 'logmel' and a 'logstft' encoder input (2 epochs each, side by side); if both train and their first
# checkpoints give finite, non-silent passages, train both to 130 epochs (PLANC held), then render, dump mags and
# score against lat16 at epoch 130 (e129.ckpt). Logs to ~/stft_enc.log. 2026-10-25.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
SMOKE=${SMOKE:-/tmp/claude-1001/-home-btadeusz-code-plaud/51505024-6aca-41e4-8645-3c5dc79493ca/scratchpad/smoke}
EX=/mnt/mariadata/datasets/research/datasize/drone_sampled/excerpts.json
R=drone_sampled_stft_sharp2048
runs=(${R}_enclogmel ${R}_enclogstft)

for p in $(pgrep -f "/home/btadeusz/planc_[q]ueue.sh"); do kill $p; done
for p in $(pgrep python); do [ "$(readlink /proc/$p/cwd)" = /home/btadeusz/code/planc ] && kill $p; done; sleep 15
echo "$(date) PLANC stopped for the smoke test"
for v in $runs; do
  rm -rf training/research/synth/stft_${v}_smoke
  SYNTH_NO_PBAR=1 $PY -m cli.train_multiple $SMOKE --configs ${v}_smoke --stages synth > ~/stft_${v}_smoke.log 2>&1 &
done
wait
ok=1
for v in $runs; do
  c=training/research/synth/stft_${v}_smoke/last.ckpt
  if [ ! -f $c ] || grep -q Traceback ~/stft_${v}_smoke.log; then echo "$(date) SMOKE FAILED $v (no checkpoint or traceback)"; ok=0; continue; fi
  $PY experiments/styles/eval_passages.py --config $SMOKE/${v}_smoke.yaml --excerpts $EX --ckpt $c --n 2 \
      --out experiments/stft/results/${v}_smoke --device cpu > /dev/null 2>&1
  $PY -c "
import soundfile as sf, numpy as np, sys
y = sf.read('experiments/stft/results/${v}_smoke/p00_recon.wav')[0]
r = float(np.sqrt(np.mean(y ** 2))); print('$v smoke p00 rms', r); sys.exit(0 if np.isfinite(r) and r > 1e-4 else 1)" || { echo "$(date) SMOKE FAILED $v (silent or nan)"; ok=0; }
done
if [ $ok = 0 ]; then
  nohup zsh /home/btadeusz/planc_queue.sh >> /home/btadeusz/planc_queue.log 2>&1 &
  echo "$(date) PLANC restarted; smoke failed, nothing launched"; exit 1
fi
echo "$(date) smoke ok"

NO_EVAL=1 experiments/stft/run.sh $runs        # holds PLANC (already stopped) and restarts it when training is done

for v in $runs; do
  experiments/tonal/eval.sh $v last t2=_tonal=0.23 t8 > ~/after_enc_$v.log 2>&1 &
  $PY experiments/styles/eval_passages.py --config configs/research_stft/$v.yaml --excerpts $EX \
      --ckpt training/research/synth/stft_$v/last.ckpt --out experiments/stft/results/$v/mags --device cpu \
      --synth-set _phase_mode=3,_median_gain=1.1,_tonal=0.23 --dump-mag > /dev/null 2>&1 &
done
c=${R}_lat16
[ -d experiments/stft/results/$c/mags_e130 ] || $PY experiments/styles/eval_passages.py --config configs/research_stft/$c.yaml \
    --excerpts $EX --ckpt training/research/synth/stft_$c/e129.ckpt --out experiments/stft/results/$c/mags_e130 --device cpu \
    --synth-set _phase_mode=3,_median_gain=1.1,_tonal=0.23 --dump-mag > /dev/null 2>&1 &
wait
cat ~/after_enc_${^runs}.log | sed 's|experiments/stft/results/||'
for v in $runs; do echo "== latents $v"; $PY experiments/tonal/active_latents.py configs/research_stft/$v.yaml training/research/synth/stft_$v/last.ckpt experiments/stft/results/$v/mags 2>&1 | tail -1; done
echo "== fine detail above 2 kHz (orig/model): lat16 e130, logmel, logstft"
$PY experiments/tonal/finestats.py experiments/stft/results/$c/mags_e130 experiments/stft/results/${^runs}/mags
echo scored
