#!/bin/zsh
# Re-export of the eight factory flow models with the bend range (same checkpoints, flow priors and options as
# export.sh / the 2026-10-26 exports; no retraining), then the streaming check at buffers 512-2048:
#   reexport_v2.sh [SET ...]   -> experiments/factory_univ/export_v2/<SET>/<SET>_flow.plaud (until 2026-12-07: _flow.{ts,json,_terrain.png})
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud
typeset -A CFG CKPT FLOW
CFG=(drone_sampled configs/research_stft/drone_sampled_stft_univ_long.yaml percussion configs/research_stft/percussion_stft_univ_long.yaml
     harbour configs/research_stft/harbour_stft_univ_long.yaml machine_halls configs/factory_univ/04_machine_halls_long.yaml
     underground configs/factory_univ/05_underground_long.yaml contact_structure configs/factory_univ/06_contact_structure_long.yaml
     drone_ambient configs/factory_univ/07_drone_ambient_long.yaml jukebox_jazz configs/factory_univ/08_jukebox_jazz_long.yaml)
CKPT=(drone_sampled training/research/synth/stft_drone_sampled_stft_univ_long/e449.ckpt
      percussion training/research/synth/stft_percussion_stft_univ_long/e394.ckpt
      harbour training/research/synth/stft_harbour_stft_univ_long/e349.ckpt
      machine_halls training/factory_univ/synth/machine_halls_long/e224.ckpt underground training/factory_univ/synth/underground_long/e209.ckpt
      contact_structure training/factory_univ/synth/contact_structure_long/e169.ckpt
      drone_ambient training/factory_univ/synth/drone_ambient_long/e159.ckpt jukebox_jazz training/factory_univ/synth/jukebox_jazz_long/e194.ckpt)
FLOW=(drone_sampled training/research/flow_prior/drone_c64/last.pt percussion training/research/flow_prior/percussion_c64/last.pt
      harbour training/research/flow_prior/harbour_c64/last.pt)
sets=($@); [ ${#sets} -eq 0 ] && sets=(drone_sampled percussion harbour machine_halls underground contact_structure drone_ambient jukebox_jazz)
for s in $sets; do
  O=experiments/factory_univ/export_v2/$s; mkdir -p $O
  flow=${FLOW[$s]:-training/factory_univ/flow_prior/${s}_c64/last.pt}
  d=$(mktemp -d); ln -s $PWD/${CKPT[$s]} $d/last.ckpt
  echo "== $s: ${CFG[$s]} ${CKPT[$s]} $flow"
  $PY -m cli.export --config ${CFG[$s]} --model_directory $d --type last --no_prior --flow_prior $flow \
      --output_path $O/${s}_flow.plaud > ~/reexport_v2_$s.log 2>&1 || { echo "export FAILED (~/reexport_v2_$s.log)"; continue; }
  grep -E "wrote terrain PNG|flow terrain render skipped|Model exported to" ~/reexport_v2_$s.log
  $PY experiments/prior_flow/stream_export.py $O/${s}_flow.plaud $O/${s}_flow_stream.wav 2>&1 | grep -vi warn
done
