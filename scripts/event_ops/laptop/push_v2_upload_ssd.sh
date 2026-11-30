#!/bin/bash
# Laptop side: when the v2 recording ends, convert it to video (about 10x smaller over the slow uplink),
# upload, decode back to images on the box, check episode/frame counts, then mark it ready.
cd ~/mosaico
D=claudeo_bisio_cube_push_v2
L=$HOME/mosaico/outputs/logs/push_v2_upload.log
log() { echo "$(date +%H:%M:%S) $*" >> $L; }
log "rerun: cache and video copy on the T7 SSD (laptop disk full)"
uv run python tools/validate_dataset.py data/$D >> $L 2>&1
mkdir -p "/run/media/beltra/T7 Shield/0_hackaton-dataset/tmp"; export TMPDIR="/run/media/beltra/T7 Shield/0_hackaton-dataset/tmp"; V="/run/media/beltra/T7 Shield/0_hackaton-dataset/_vid"; export HF_DATASETS_CACHE="/run/media/beltra/T7 Shield/0_hackaton-dataset/hf_datasets_cache"; rm -rf "$V/$D"
log "convert to video"
uv run python tools/conv_fast/convert_to_video.py data/$D "$V/$D" >> $L 2>&1 || { log "convert_to_video FAILED"; exit 1; }
du -sh data/$D "$V/$D" >> $L
log "upload"
for i in 1 2 3; do rsync -ah --partial "$V/$D/" hackathon:~/mosaico/data/_vid/$D/ >> $L 2>&1 && break; sleep 60; done
LS=$(du -sb "$V/$D" | cut -f1)
EP=$(python3 -c "import json;i=json.load(open('data/$D/meta/info.json'));print(i['total_episodes'],i['total_frames'])")
log "decode on the box"
ssh hackathon "cd ~/mosaico && [ \$(du -sb data/_vid/$D | cut -f1) = $LS ] || { echo size mismatch; exit 1; }
  rm -rf data/$D && env -u LD_LIBRARY_PATH .venv/bin/python tools/conv_fast/convert_to_images.py data/_vid/$D data/$D || exit 1
  BE=\$(python3 -c \"import json;i=json.load(open('data/$D/meta/info.json'));print(i['total_episodes'],i['total_frames'])\")
  [ \"\$BE\" = \"$EP\" ] && touch data/.ready_$D && echo \"marked ready: \$BE\"" >> $L 2>&1
log "done"
