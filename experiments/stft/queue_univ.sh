#!/bin/zsh
# Universal synth short test (2026-10-26): seed the drone and percussion runs from their StftSynth models (STFT rows at
# their own level, oscillators silent, tonal loss on: configs/research_stft/*_stft_univ.yaml), train both 20 min side
# by side (PLANC held), then passages, the energy split, scores, export and the nn~ stream test. Logs to ~/stft_univ.log.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
runs=($@); [ $#runs = 0 ] && runs=(drone_sampled_stft_univ percussion_stft_univ)
src() { case $1 in drone*) echo training/research/synth/stft_drone_sampled_stft_sharp2048/last-v1.ckpt;;
                   percussion*) echo training/research/synth/stft_percussion_stft_sharp/last.ckpt;; esac }
for r in $runs; do $PY experiments/stft/seed_univ.py $(src $r) $r 0 || exit 1; done
NO_EVAL=1 experiments/stft/run.sh $runs
R=experiments/stft/results
for r in $runs; do
  st=${r%_stft*}; ck=$(ls -t training/research/synth/stft_$r/last*.ckpt | head -1)
  $PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml --excerpts /mnt/mariadata/datasets/research/datasize/$st/excerpts.json \
      --ckpt $ck --out $R/$r/last --device cpu --n 4 > /dev/null 2>&1
  $PY experiments/stft/univ_split.py configs/research_stft/$r.yaml $ck 2>&1 | grep -vEi "warn|Loading|Building|audio_cpu"
  CUDA_VISIBLE_DEVICES= $PY -m cli.export --config configs/research_stft/$r.yaml --type last --no_prior --output_path $R/$r/$r.ts \
      > ~/univ_export_$r.log 2>&1 && $PY experiments/stft/stream_test.py $R/$r/$r.ts $R/$r/last/p00_orig.wav $R/$r/last/p00_stream.wav 2>&1 \
      | grep -vi warn || echo "export FAILED for $r (~/univ_export_$r.log)"
done
$PY experiments/tonal/universal_score.py "drone:20 min=$R/drone_sampled_stft_univ/last/{}_recon.wav" \
    "percussion:20 min=$R/percussion_stft_univ/last/{}_recon.wav"
echo scored
