#!/bin/zsh
# The sixteen factory1-3 models (noise-band synth + discrete prior, 2026-10-20/21 exports in models/factory{1,2,3}/) as
# .plaud files, converted from their .ts / .json / _terrain.png without retraining; each conversion checks the new file
# against the old .ts and writes nothing if an output differs:
#   to_plaud_discrete.sh   -> models/factoryN/<name>.plaud next to <name>.ts
# The old exports did not record their checkpoints: the provenance gives the config and the training directories.
PLAUD=${PLAUD:-/home/btadeusz/code/plaud}
cd ${0:A:h}/../..
PY=${PY:-/home/btadeusz/miniconda3/envs/plaud/bin/python}
for d in factory1 factory2 factory3; do
  for ts in $PLAUD/models/$d/*.ts; do
    n=${ts:t:r}
    cfg=$(grep -l "^  name: $n\$" $PLAUD/configs/$d/*.yaml | head -1)
    echo "== $d/$n: $cfg"
    PYTHONPATH=$PWD $PY tools/ts_to_plaud.py $ts --id $n --name "${n//_/ } (discrete prior, $d)" --config $cfg \
        --source_torch 2.1.2+cu121 > ~/to_plaud_${d}_$n.log 2>&1 && grep -E '"(decode|decode_bent|encode|prior|synth_reset|prior_reset)_max_diff"|"bytes"|"seconds"' ~/to_plaud_${d}_$n.log | tr -d '\n '; echo
    [ -f ${ts:r}.plaud ] || { echo "  FAILED: see ~/to_plaud_${d}_$n.log"; tail -3 ~/to_plaud_${d}_$n.log; }
  done
done
