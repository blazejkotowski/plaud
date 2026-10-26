#!/bin/zsh
# Passages (first 4), oscillator/STFT energy split and, with EXPORT=1, export + nn~ stream test of one universal-synth
# checkpoint:  eval_univ.sh RUN [CKPT_NAME (default: newest last*)] -> experiments/stft/results/RUN/<name>
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
r=$1; st=${r%_stft*}; R=experiments/stft/results
if [ -n "$2" ]; then ck=training/research/synth/stft_$r/$2.ckpt; name=$2; else ck=$(ls -t training/research/synth/stft_$r/last*.ckpt | head -1); name=last; fi
$PY experiments/styles/eval_passages.py --config configs/research_stft/$r.yaml --excerpts /mnt/mariadata/datasets/research/datasize/$st/excerpts.json \
    --ckpt $ck --out $R/$r/$name --device cpu --n 4 > /dev/null 2>&1
$PY experiments/stft/univ_split.py configs/research_stft/$r.yaml $ck 2>&1 | grep -vEi "warn|Loading|Building|audio_cpu"
if [ -n "$EXPORT" ]; then
  CUDA_VISIBLE_DEVICES= $PY -m cli.export --config configs/research_stft/$r.yaml --type last --no_prior --output_path $R/$r/$r.ts \
      > ~/univ_export_$r.log 2>&1 && $PY experiments/stft/stream_test.py $R/$r/$r.ts $R/$r/$name/p00_orig.wav $R/$r/$name/p00_stream.wav 2>&1 \
      | grep -vi warn || echo "export FAILED for $r (~/univ_export_$r.log)"
fi
