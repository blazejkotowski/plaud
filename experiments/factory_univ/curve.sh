#!/bin/zsh
# Learning curve of a factory-set run: render the 4 eval passages of every eNN.ckpt (and last*.ckpt with LAST=1) not rendered
# yet (CPU, 2 threads, one job) and score them next to the set's factory model (universal_score.py, + tonal_excess.py):
#   curve.sh SET RUN STEM        e.g. curve.sh machine_halls machine_halls 04_machine_halls
# renders to experiments/factory_univ/results/SET/RUN/<ckpt>/pNN_{orig,recon}.wav
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2}
set_=$1; r=$2; stem=$3; R=experiments/factory_univ/results/$set_; D=training/factory_univ/synth/$r
cks=($(ls $D/e*.ckpt(N) | sort -V)); [ -n "$LAST" ] && cks+=($D/last.ckpt)
[ -n "$ONLY" ] && cks=(${=ONLY})
for c in $cks; do
  e=$(basename $c .ckpt)
  [ -f $R/$r/$e/p03_recon.wav ] || $PY experiments/styles/eval_passages.py --config configs/factory_univ/$stem.yaml \
      --excerpts experiments/factory_univ/excerpts/$set_.json --ckpt $c --out $R/$r/$e --device cpu --n 4 > /dev/null 2>&1
done
args=("${set_}:orig=$R/$r/${$(ls $R/$r | sort -V | head -n 1)}/{}_orig.wav" "${set_}:factory=$R/factory/{}_recon.wav")
for d in $(ls -d $R/$r/*(N/) | sort -V); do args+=("${set_}:$(basename $d)=$d/{}_recon.wav"); done
$PY experiments/tonal/universal_score.py $args
echo "-- tonal excess (dB, all frames / quiet frames; factory first)"
ex=("factory=$R/factory/{}_recon.wav"); for d in $(ls -d $R/$r/*(N/) | sort -V | tail -n ${TAIL:-4}); do ex+=("$(basename $d)=$d/{}_recon.wav"); done
$PY experiments/tonal/tonal_excess.py "$R/$r/${$(ls $R/$r | sort -V | head -n 1)}/{}_orig.wav" $ex
