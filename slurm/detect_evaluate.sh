#!/bin/bash
#SBATCH --job-name=asb-detect-eval
#SBATCH --account=oz000                 # CHANGE to your project, or override: sbatch --account=ozXXX
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#
# Object-detection evaluation matrix: every detection model on every test set.
#
#   models (adapters in $RUNS_DIR):   detect_micro, detect_phone  [+ zero-shot base model]
#   test sets:                        microscopic, smartphone
#
# Writes $RESULTS_DIR/detect/<model>_on_<testset>/detections_*.jsonl. Scoring runs on the CPU
# afterwards (slurm/detect_metrics.sh), automatically at the end of a non-array job.
#
#   sbatch slurm/detect_evaluate.sh
# Split the work over GPUs: an array job, each task predicts its share of every test set
# (then run slurm/detect_metrics.sh once all tasks have finished):
#   sbatch --array=0-3 slurm/detect_evaluate.sh
#   sbatch --dependency=afterok:<array_jobid> slurm/detect_metrics.sh
#
# A microscope test image has ~61 tiles and every tile needs a generated answer, so by default
# a seeded, class-stratified subset of MICRO_MAX_IMAGES test images is used (0 = all 1,781).
# Finished shards are skipped when resubmitted; FORCE=1 recomputes them.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"

MODELS="${MODELS:-detect_micro detect_phone}"
TESTSETS="${TESTSETS:-microscopic smartphone}"
SPLIT="${SPLIT:-test}"
ZERO_SHOT="${ZERO_SHOT:-1}"
FORCE="${FORCE:-0}"
MICRO_MAX_IMAGES="${MICRO_MAX_IMAGES:-300}"
MACRO_MAX_IMAGES="${MACRO_MAX_IMAGES:-0}"
DETECT_DIR="${DETECT_DIR:-${RESULTS_DIR}/detect}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
NUM_SHARDS="${SLURM_ARRAY_TASK_COUNT:-1}"
read -r -a EXTRA_ARGS <<< "${EVAL_ARGS:-}"

testset_args() {   # same image handling for every model; keep in sync with train_detect.sh
    if [[ "$1" == "microscopic" ]]; then
        echo "--tile_size 512 --tile_overlap 0.1 --max_pixels $((512 * 512)) --max_images ${MICRO_MAX_IMAGES}"
    else
        echo "--tile_size 0 --max_pixels $((1024 * 28 * 28)) --max_images ${MACRO_MAX_IMAGES}"
    fi
}
testset_config() {
    if [[ "$1" == "microscopic" ]]; then echo "${MICRO_CLASS_CONFIG}"; else echo "${MACRO_CLASS_CONFIG}"; fi
}

predict() {   # predict <name> <adapter_dir|none> <testset> [extra args...]
    local name="$1" adapter="$2" testset="$3"; shift 3
    local out="${DETECT_DIR}/${name}_on_${testset}"
    [[ "${SPLIT}" != "test" ]] && out="${out}_${SPLIT}"
    local tag; tag=$(printf "%03dof%03d" "${SHARD}" "${NUM_SHARDS}")
    if [[ -f "${out}/detections_${tag}.jsonl" && "${FORCE}" != "1" ]]; then
        echo "skip ${out} shard ${tag} (exists)"; return
    fi
    echo ">>> ${name} on ${testset} (shard ${tag})"
    srun python -m src.detect predict \
        --adapter_dir "${adapter}" \
        --data_dir "${DATA_DIR}" \
        --manifest "${MANIFEST}" \
        --split "${SPLIT}" \
        --modality "${testset}" \
        --num_shards "${NUM_SHARDS}" --shard "${SHARD}" \
        --num_workers $(( ${SLURM_CPUS_PER_TASK:-8} - 1 )) \
        --output_dir "${out}" \
        "$@" \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
}

for model in ${MODELS}; do
    if [[ ! -f "${RUNS_DIR}/${model}/adapter_config.json" ]]; then
        echo "WARNING: no adapter in ${RUNS_DIR}/${model}, skipping"; continue
    fi
    for testset in ${TESTSETS}; do
        # shellcheck disable=SC2046
        predict "${model}" "${RUNS_DIR}/${model}" "${testset}" $(testset_args "${testset}")
    done
done
if [[ "${ZERO_SHOT}" == "1" ]]; then
    for testset in ${TESTSETS}; do
        # shellcheck disable=SC2046
        predict zeroshot none "${testset}" --class_config "$(testset_config "${testset}")" \
            --base_model "${MODEL_NAME}" $(testset_args "${testset}")
    done
fi

if [[ "${NUM_SHARDS}" == "1" ]]; then
    bash slurm/detect_metrics.sh
else
    echo "Array task ${SHARD} of ${NUM_SHARDS} done. When all are finished: sbatch slurm/detect_metrics.sh"
fi
