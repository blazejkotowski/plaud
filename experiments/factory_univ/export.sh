#!/bin/zsh
# Export (.plaud) of a factory set with its flow prior, and the streaming check at buffers 512-2048:
#   export.sh SET CONFIG CKPT   -> experiments/factory_univ/export/<SET>/<SET>_flow.plaud (until 2026-12-07: _flow.{ts,json,_terrain.png})
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
set_=$1; cfg=$2; ckpt=$3; O=experiments/factory_univ/export/$set_; mkdir -p $O
d=$(mktemp -d); ln -s $PWD/$ckpt $d/last.ckpt
$PY -m cli.export --config $cfg --model_directory $d --type last --no_prior --flow_prior training/factory_univ/flow_prior/${set_}_c64/last.pt \
    --output_path $O/${set_}_flow.plaud > ~/factory_univ_export_$set_.log 2>&1 || { echo "export FAILED (~/factory_univ_export_$set_.log)"; exit 1; }
grep -E "wrote terrain PNG|flow terrain render skipped|Model exported to" ~/factory_univ_export_$set_.log
$PY experiments/prior_flow/stream_export.py $O/${set_}_flow.plaud $O/${set_}_flow_stream.wav 2>&1 | grep -vi warn
