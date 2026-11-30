#!/bin/bash
# Ship an image dataset to the box as video (much smaller over the slow uplink), decode it back to
# images there, check episode/frame counts, then touch data/.ready_<name>.
#   bash outputs/ship_via_video.sh <dataset dir>
set -uo pipefail
SRC="$1"; D=$(basename "$SRC")
T="/run/media/beltra/T7 Shield/0_hackaton-dataset"
export HF_DATASETS_CACHE="$T/hf_datasets_cache" TMPDIR="$T/tmp"
mkdir -p "$TMPDIR" "$T/_vid"
L=$HOME/mosaico/outputs/logs/ship_$D.log
log() { echo "$(date +%H:%M:%S) $*" >> $L; }
cd ~/mosaico
V="$T/_vid/$D"; rm -rf "$V"
log "convert $SRC to video"
uv run python tools/conv_fast/convert_to_video.py "$SRC" "$V" >> $L 2>&1 || { log "convert_to_video FAILED"; exit 1; }
du -sh "$SRC" "$V" >> $L
log "upload"
for i in 1 2 3; do rsync -ah --partial "$V/" hackathon:~/mosaico/data/_vid/$D/ >> $L 2>&1 && break; sleep 60; done
LS=$(du -sb "$V" | cut -f1)
EP=$(python3 -c "import json,sys;i=json.load(open(sys.argv[1]));print(i['total_episodes'],i['total_frames'])" "$SRC/meta/info.json")
log "decode on the box"
ssh hackathon "cd ~/mosaico && [ \$(du -sb data/_vid/$D | cut -f1) = $LS ] || { echo size mismatch; exit 1; }
  rm -rf data/$D && env -u LD_LIBRARY_PATH .venv/bin/python tools/conv_fast/convert_to_images.py data/_vid/$D data/$D || exit 1
  BE=\$(python3 -c \"import json;i=json.load(open('data/$D/meta/info.json'));print(i['total_episodes'],i['total_frames'])\")
  [ \"\$BE\" = \"$EP\" ] && touch data/.ready_$D && echo \"marked ready: \$BE\"" >> $L 2>&1
log "done"
