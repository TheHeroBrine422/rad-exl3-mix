#!/bin/bash
# stage-colo.sh: on colo, lay out stage/<family>/<Model>/ = the container (hard link) + that model's licence files from its source repo,
# and write MANIFEST.sha256 (sha256 of every staged file, relative to stage/). Only containers with a passed chk/ are staged.
cd /data/work/w255 || exit 1
mkdir -p stage
grep -v '^#' models.tsv | while IFS=$'\t' read -r folder file repo tpl ref sets lic; do
  [ -f chk/$file.json ] && [ -f rad/$file ] || { echo "NOT READY $file"; continue; }
  model=${file%-iq8r.rad}
  d=stage/$folder/$model; mkdir -p $d
  ln -f rad/$file $d/$file
  src=hf/${repo//\//_}
  for l in ${lic//,/ }; do cp -r $src/$l $d/; done
done
(cd stage && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum | sed 's# \./# #' > MANIFEST.sha256.part && mv MANIFEST.sha256.part MANIFEST.sha256)
wc -l stage/MANIFEST.sha256
