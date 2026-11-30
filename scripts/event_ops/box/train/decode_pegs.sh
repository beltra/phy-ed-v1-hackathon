#!/bin/bash
cd ~/mosaico
D=claudeo_bisio_pegs_cube
rm -rf data/$D && env -u LD_LIBRARY_PATH .venv/bin/python tools/conv_fast/convert_to_images.py data/_vid/$D data/$D || exit 1
BE=$(python3 -c "import json;i=json.load(open('data/$D/meta/info.json'));print(i['total_episodes'],i['total_frames'])")
echo "decoded: $BE"
[ "$BE" = '40 20800' ] && touch data/.ready_$D && echo marked ready
