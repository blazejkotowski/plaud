#!/bin/zsh
# Universal synth short test (2026-10-26): seed the drone and percussion runs from their StftSynth models (STFT rows at
# their own level, oscillators silent, tonal loss on: configs/research_stft/*_stft_univ.yaml), train both 20 min side
# by side (PLANC held), then passages, the energy split, scores, export and the nn~ stream test. Logs to ~/stft_univ.log.
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
runs=($@); [ $#runs = 0 ] && runs=(drone_sampled_stft_univ percussion_stft_univ)
src() { case $1 in drone*) echo training/research/synth/stft_drone_sampled_stft_sharp2048/last-v1.ckpt;;
                   percussion*) echo training/research/synth/stft_percussion_stft_sharp/last.ckpt;;
                   harbour*) echo training/research/synth/stft_harbour_stft_sharp/last.ckpt;; esac }
for r in $runs; do $PY experiments/stft/seed_univ.py $(src $r) $r 0 || exit 1; done
NO_EVAL=1 experiments/stft/run.sh $runs
args=()
for r in $runs; do
  EXPORT=1 experiments/stft/eval_univ.sh $r
  args+=("${r%%_*}:$r=experiments/stft/results/$r/last/{}_recon.wav")
done
$PY experiments/tonal/universal_score.py $args
echo scored
