#!/bin/zsh
# Pack one finished universal synth + flow prior model: ~/Downloads/plaud_univ_flow/<NN>_<name>.zip
#   pack.sh NN NAME EXPORT_BASE DATASET_DIR README.txt
# EXPORT_BASE: path without extension of the export (X.ts, X.json, X_terrain.png). DATASET_DIR: where CREDITS.md /
# manifest.jsonl live (the zip carries CREDITS.md, else the manifest as credits_manifest.jsonl).
set -e
nn=$1; name=$2; base=$3; ds=$4; readme=$5
out=$HOME/Downloads/plaud_univ_flow; mkdir -p $out
tmp=$(mktemp -d)/$name; mkdir -p $tmp
cp $base.ts $tmp/$name.ts; cp $base.json $tmp/$name.json; cp ${base}_terrain.png $tmp/${name}_terrain.png
cp $readme $tmp/README.txt
if [ -f $ds/CREDITS.md ]; then cp $ds/CREDITS.md $tmp/CREDITS.md
elif [ -f $ds/manifest.jsonl ]; then cp $ds/manifest.jsonl $tmp/credits_manifest.jsonl; fi
rm -f $out/${nn}_$name.zip
(cd $(dirname $tmp) && zip -q -r $out/${nn}_$name.zip $name)
echo $out/${nn}_$name.zip; unzip -l $out/${nn}_$name.zip | tail -n +4 | head -8
