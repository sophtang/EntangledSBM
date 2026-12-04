#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
variant=${1:-ce}
if (( $# > 0 )); then shift; fi
case "$variant" in
    ce|lv) model=(--vel_conditioned); objective=$variant ;;
    *) echo "Usage: $0 [ce|lv] [training arguments]" >&2; exit 2 ;;
esac

run="veres-$variant-$(date +%Y%m%d-%H%M%S)-$$"
exec "${PYTHON:-python}" train_cell.py \
    --config_path "configs/veres.yaml" --save_dir "results/$run" --root_dir "results/$run" \
    --run_name "$run" --objective "$objective" --kT 0.1 --friction 1.0 \
    --num_rollouts 100 --trains_per_rollout 1000 --num_steps 100 \
    --num_samples 64 --num_particles 16 --batch_size 64 --buffer_size 1000 \
    --sigma 0.1 --use_delta_to_target --self_normalize --unseen "${model[@]}" "$@"
