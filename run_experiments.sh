#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    "") dry_run=false ;;
    --dry-run) dry_run=true ;;
    -h|--help)
        printf 'Usage: %s [--dry-run]\n' "$0"
        exit 0
        ;;
    *)
        printf 'Usage: %s [--dry-run]\n' "$0" >&2
        exit 2
        ;;
esac
if (( $# > 1 )); then
    printf 'Usage: %s [--dry-run]\n' "$0" >&2
    exit 2
fi

cd "$(dirname "$0")"
run_root="runs/sweep_$(date +%Y%m%d_%H%M%S)_$$"
if ! "$dry_run"; then
    command -v srun >/dev/null || { printf 'srun is required. Run this script on the cluster.\n' >&2; exit 1; }
    mkdir -p runs
    mkdir "$run_root"
fi
printf 'Results directory: %s\n' "$run_root"

pids=()
jobs=()
failed=0

cancel_jobs() {
    if [[ -n ${pids[0]+set} ]]; then
        kill "${pids[@]}" 2>/dev/null || true
        wait
    fi
    exit "$1"
}
trap 'cancel_jobs 130' INT
trap 'cancel_jobs 143' TERM

launch_pair() {
    local variant=$1 model job output_dir
    local -a encoder decoder command
    read -r -a encoder <<< "$2"
    read -r -a decoder <<< "$3"

    for model in hourglass unet; do
        job="${model}_${variant}"
        output_dir="$run_root/$job"
        command=(
            srun -p rtx6000 --gres=gpu:1 --cpus-per-task=8 --mem=12GB
            python3 -u train_experiment.py --model "$model"
            --encoder "${encoder[@]}" --decoder "${decoder[@]}"
            --output-dir "$output_dir"
        )
        if "$dry_run"; then
            printf '%q ' "${command[@]}"
            printf '> %q 2>&1\n' "$output_dir/train.log"
        else
            mkdir "$output_dir"
            "${command[@]}" > "$output_dir/train.log" 2>&1 &
            pids+=("$!")
            jobs+=("$job")
            printf 'Launched %s\n' "$job"
        fi
    done
}

wait_for_wave() {
    local i job status
    for i in "${!pids[@]}"; do
        job=${jobs[i]}
        if wait "${pids[i]}"; then
            printf 'Finished %s\n' "$job"
        else
            status=$?
            printf 'Failed %s (exit %s). See %s/%s/train.log\n' "$job" "$status" "$run_root" "$job" >&2
            failed=$((failed + 1))
        fi
    done
    pids=()
    jobs=()
}

printf 'Wave 1 of 2\n'
launch_pair narrower_a '3 8 16 32' '32 16 8 4'
launch_pair wider_a '3 24 48 96' '96 48 24 12'
launch_pair depth_2 '3 16 64' '64 16 8'
launch_pair depth_4 '3 16 32 64 64' '64 64 32 16 8'
wait_for_wave

printf 'Wave 2 of 2\n'
launch_pair narrower_b '3 12 24 48' '48 24 12 6'
launch_pair wider_b '3 32 64 128' '128 64 32 16'
launch_pair depth_1 '3 64' '64 8'
launch_pair depth_5 '3 16 32 64 64 64' '64 64 64 32 16 8'
wait_for_wave

if (( failed > 0 )); then
    printf '%s of 16 training jobs failed. Results and logs: %s\n' "$failed" "$run_root" >&2
    exit 1
fi
if ! "$dry_run"; then
    printf 'All 16 training jobs finished. Results and logs: %s\n' "$run_root"
fi
