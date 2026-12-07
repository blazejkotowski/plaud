#!/bin/zsh
# The eight factory flow models (export_v2: the 2026-12-07 re-export with the bend range) as .plaud files, converted from
# their .ts / .json / _terrain.png without retraining; each conversion checks the new file against the old .ts and writes
# nothing if an output differs:
#   to_plaud.sh README_DIR [SET ...]   -> experiments/factory_univ/export_v2/<SET>/<SET>_flow.plaud
# README_DIR holds <SET>.txt (the README of each set's zip in ~/Downloads/plaud_univ_flow_v2/).
PLAUD=${PLAUD:-/home/btadeusz/code/plaud}      # where the training runs and exports are
cd ${0:A:h}/../..
PY=${PY:-/home/btadeusz/miniconda3/envs/plaud/bin/python}
rd=$1; shift
typeset -A FLOW
FLOW=(drone_sampled training/research/flow_prior/drone_c64/last.pt percussion training/research/flow_prior/percussion_c64/last.pt
      harbour training/research/flow_prior/harbour_c64/last.pt)
sets=($@); [ ${#sets} -eq 0 ] && sets=(drone_sampled percussion harbour machine_halls underground contact_structure drone_ambient jukebox_jazz)
for s in $sets; do
  E=$PLAUD/experiments/factory_univ/export_v2/$s/${s}_flow
  flow=$PLAUD/${FLOW[$s]:-training/factory_univ/flow_prior/${s}_c64/last.pt}
  # the synth checkpoint and config the flow prior was trained on (recorded in its checkpoint)
  read cfg ckpt <<< $($PY -c "import torch,sys; c=torch.load(sys.argv[1],map_location='cpu',weights_only=False); print(c['config'], c['ckpt'])" $flow 2>/dev/null)
  echo "== $s: $cfg $ckpt $flow"
  PYTHONPATH=$PWD $PY tools/ts_to_plaud.py $E.ts --out $E.plaud --id ${s}_flow --name "${s//_/ }" \
      --readme $rd/$s.txt --config $PLAUD/$cfg --synth_ckpt $PLAUD/$ckpt --flow_ckpt $flow \
      --source_torch 2.1.2+cu121 > ~/to_plaud_$s.log 2>&1 && grep -E '"(decode|decode_bent|encode|prior|prior_options|synth_reset|prior_reset)_max_diff"|"bytes"|"seconds"' ~/to_plaud_$s.log | tr -d '\n '; echo
  [ -f $E.plaud ] || echo "  FAILED: see ~/to_plaud_$s.log"
done
