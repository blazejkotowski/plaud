#!/bin/zsh
# Pack the re-exported factory models (bend range) as ~/Downloads/plaud_univ_flow_v2/NN_<set>.zip, the layout of
# ~/Downloads/plaud_univ_flow/: <set>/ with the .ts, .json, terrain PNG, README.txt (given per set in README_DIR) and the
# credits taken from the old zip (CREDITS.md or credits_manifest.jsonl).
#   pack_v2.sh README_DIR
set -e
cd /home/btadeusz/code/plaud
rd=$1; out=$HOME/Downloads/plaud_univ_flow_v2; old=$HOME/Downloads/plaud_univ_flow; mkdir -p $out
n=0
for s in drone_sampled percussion harbour machine_halls underground contact_structure drone_ambient jukebox_jazz; do
  n=$((n + 1)); nn=$(printf %02d $n); E=experiments/factory_univ/export_v2/$s/${s}_flow
  tmp=$(mktemp -d); mkdir $tmp/$s
  cp $E.ts $tmp/$s/$s.ts; cp $E.json $tmp/$s/$s.json; cp ${E}_terrain.png $tmp/$s/${s}_terrain.png; cp $rd/$s.txt $tmp/$s/README.txt
  (cd $tmp && unzip -q -o $old/${nn}_$s.zip "$s/CREDITS.md" "$s/credits_manifest.jsonl" 2>/dev/null || true)
  rm -f $out/${nn}_$s.zip
  (cd $tmp && zip -q -r $out/${nn}_$s.zip $s)
  unzip -l $out/${nn}_$s.zip | tail -n +4 | head -7 | awk '{print "  " $4}'
  rm -rf $tmp
done
