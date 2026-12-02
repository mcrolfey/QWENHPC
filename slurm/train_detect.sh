#!/bin/bash
#SBATCH --job-name=asb-train-detect
#SBATCH --account=oz000                 # CHANGE to your project, or override: sbatch --account=ozXXX
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#
# Fine-tune Qwen2.5-VL to answer with bounding boxes (object detection), on one image type:
#   sbatch --export=ALL,MODALITY=microscopic slurm/train_detect.sh   # -> $RUNS_DIR/detect_micro
#   sbatch --export=ALL,MODALITY=smartphone  slurm/train_detect.sh   # -> $RUNS_DIR/detect_phone
# Same QLoRA recipe and image handling as the classification models (train_micro.sh /
# train_phone.sh); only the question and answer differ. Extra arguments go to src.train.
# Re-submitting the same job resumes from the latest checkpoint.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"

MODALITY="${MODALITY:-microscopic}"
if [[ "${MODALITY}" == "microscopic" ]]; then
    OUT="${OUT:-${RUNS_DIR}/detect_micro}"
    ARGS=(--class_config "${MICRO_CLASS_CONFIG}" --epochs 1
          --tile_size 512 --tile_overlap 0.1 --max_tiles_per_image 4 --empty_tiles_per_image 1
          --max_val_tiles_per_image 2 --max_val_images 300 --max_pixels $((512 * 512)))
elif [[ "${MODALITY}" == "smartphone" ]]; then
    OUT="${OUT:-${RUNS_DIR}/detect_phone}"
    ARGS=(--class_config "${MACRO_CLASS_CONFIG}" --epochs 3 --tile_size 0 --max_pixels $((1024 * 28 * 28)))
else
    echo "ERROR: MODALITY must be microscopic or smartphone" >&2; exit 1
fi

srun python -m src.train \
    --task detect \
    --modality "${MODALITY}" \
    --data_dir "${DATA_DIR}" \
    --manifest "${MANIFEST}" \
    --model_name "${MODEL_NAME}" \
    --output_dir "${OUT}" \
    --batch_size 2 \
    --grad_accum 8 \
    --learning_rate 1e-4 \
    --online_aug \
    "${ARGS[@]}" \
    "$@"

echo "Done: adapter in ${OUT}"
