#!/bin/zsh
# The reference for a factory set: its mono factory model (factory1-3 config, noise-band synth) rendered on the set's
# 4 eval passages -> experiments/factory_univ/results/<set>/factory/pNN_{orig,recon}.wav   (ref_render.sh SET [...])
cd /home/btadeusz/code/plaud
PY=/home/btadeusz/miniconda3/envs/ddsp/bin/python
export PYTHONPATH=/home/btadeusz/code/plaud OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
typeset -A CFG=(underground configs/factory3/02_underground_nosilence.yaml contact_structure configs/factory3/08_contact_structure_nosilence.yaml
                drone_ambient configs/factory2/06_drone_ambient_nosilence.yaml jukebox_jazz configs/factory1/01_jukebox_jazz.yaml
                machine_halls configs/factory3/06_machine_halls_nosilence.yaml)
typeset -A CK=(underground training/synth/underground_nosilence contact_structure training/synth/contact_structure_nosilence
               drone_ambient training/synth/drone_ambient_nosilence jukebox_jazz training/synth/jukebox_jazz
               machine_halls training/synth/machine_halls_nosilence)
for s in $@; do
  c=$CK[$s]/last.ckpt; [ -f $c ] || c=$CK[$s]/best.ckpt
  $PY experiments/styles/eval_passages.py --config $CFG[$s] --excerpts /mnt/mariadata/datasets/research/datasize/$s/excerpts.json \
      --ckpt $c --out experiments/factory_univ/results/$s/factory --device cpu --n 4 > /dev/null 2>&1 && echo "$s ok" || echo "$s FAILED"
done
