#!/usr/bin/env bash
# Score a prediction file with NVIDIA's official AI City MTMC evaluator (3D-IoU HOTA).
# Usage: tools/score.sh <gt.txt> <pred.txt> <scenes.json> <out_dir> [num_frames=9000] [frame_start=0]
# EVAL_PYTHON: Python environment with spatialai-data-utils' requirements, torch and pytorch3d (see README).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDU="${SDU:-$ROOT/third_party/vss/libs/analytics/spatialai-data-utils}"
mkdir -p "$4"
PYTHONPATH="$SDU" "${EVAL_PYTHON:-python}" "$SDU/tools/evaluation/evaluate_aicity_mtmc.py" \
  --ground_truth_file "$1" --input_file "$2" --scene_id_2_scene_name_file "$3" --output_dir "$4" \
  --num_frames_to_eval "${5:-9000}" --frame_start "${6:-0}" --quiet > "$4/eval.log" 2>&1
python3 - "$4/aicity_mtmc_hota_summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k, v in d.items():
    if k not in ("per_scene_per_class", "scene_id_to_name", "per_scene_object_counts"):
        print(k, v if not isinstance(v, dict) else {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
PY
