#!/bin/bash
#SBATCH --job-name=asb-detect-metrics
#SBATCH --account=oz000                 # CHANGE to your project, or override: sbatch --account=ozXXX
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#
# Scores every detection run in $RESULTS_DIR/detect (CPU only) and runs the comparisons.
# Also works directly on the login node:  bash slurm/detect_metrics.sh
#
# Per run (<model>_on_<testset>/): metrics.json (mAP at IoU 0.5 and 0.5:0.95, precision /
# recall / F1 at IoU 0.5, per class, bootstrap 95% CIs over specimens), per_class_<view>.csv,
# predictions.csv (image level: any asbestos box = asbestos found) and previews/.
# Views: any (class-agnostic), binary (asbestos / non-asbestos boxes), type (original classes,
# in-domain only) and shared (configs/class_mapping_shared.yaml).
# Fibre-friendly scores: mAP at IoU 0.25 / 0.1, the "hit" rule (a box mostly inside the other),
# on-fibre precision / covered recall, and all of it again with tile pieces stitched
# (views_stitched, previews_stitched/).
# Label agreement: do located boxes carry the annotated class (box_label_agreement), and does
# the class read off the boxes match the image's class label (image_level_from_boxes; also from
# the annotated boxes, as a ceiling)? Tables: summary.csv and summary_labels.csv.
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"

DETECT_DIR="${DETECT_DIR:-${RESULTS_DIR}/detect}"
CLASS_MAPPING="${CLASS_MAPPING-configs/class_mapping_shared.yaml}"
PREVIEWS="${PREVIEWS:-20}"
BOOTSTRAP="${BOOTSTRAP:-500}"
MAPPING_ARGS=()
if [[ -n "${CLASS_MAPPING}" ]]; then MAPPING_ARGS=(--class_mapping "${CLASS_MAPPING}"); fi

for run in "${DETECT_DIR}"/*_on_*/; do
    run="${run%/}"
    ls "${run}"/detections_*.jsonl >/dev/null 2>&1 || continue
    echo ">>> metrics ${run}"
    python -m src.detect metrics --run_dir "${run}" --bootstrap "${BOOTSTRAP}" --previews "${PREVIEWS}" \
        ${MAPPING_ARGS[@]+"${MAPPING_ARGS[@]}"}
done

mkdir -p "${DETECT_DIR}/comparisons"
compare() {   # compare <run a> <run b> <out-name> <name_a> <name_b>
    local a="${DETECT_DIR}/$1" b="${DETECT_DIR}/$2"
    if [[ -f "${a}/metrics.json" && -f "${b}/metrics.json" ]]; then
        python -m src.detect compare --a "${a}" --b "${b}" --name_a "$4" --name_b "$5" \
            --bootstrap "${BOOTSTRAP}" --output "${DETECT_DIR}/comparisons/$3.json"
        # image level (asbestos found / not found), McNemar or Fisher as in the classification runs
        python -m src.evaluate compare --a "${a}/predictions.csv" --b "${b}/predictions.csv" \
            --name_a "$4" --name_b "$5" --task binary --output "${DETECT_DIR}/comparisons/$3_image_level.json"
        # image class read off the boxes: original classes (same class list only) and shared classes
        python -m src.evaluate compare --a "${a}/predictions.csv" --b "${b}/predictions.csv" \
            --name_a "$4" --name_b "$5" --task type --output "${DETECT_DIR}/comparisons/$3_image_type.json" || true
        if [[ -f "${a}/predictions_shared.csv" && -f "${b}/predictions_shared.csv" ]]; then
            python -m src.evaluate compare --a "${a}/predictions_shared.csv" --b "${b}/predictions_shared.csv" \
                --name_a "$4" --name_b "$5" --task type \
                --output "${DETECT_DIR}/comparisons/$3_image_type_shared.json" || true
        fi
    else
        echo "skip comparison $3 (missing $1 or $2)"
    fi
}
# Main research question: microscope vs macro images (in-domain models, different images: unpaired)
compare detect_micro_on_microscopic detect_phone_on_smartphone micro_vs_phone microscopic smartphone
# Cross-domain transfer (same test images: paired)
compare detect_micro_on_microscopic detect_phone_on_microscopic microtest_micro_vs_phone_model micro_model phone_model
compare detect_phone_on_smartphone detect_micro_on_smartphone phonetest_phone_vs_micro_model phone_model micro_model
# Fine-tuning gain over the zero-shot base model (paired)
compare detect_micro_on_microscopic zeroshot_on_microscopic micro_vs_zeroshot finetuned zeroshot
compare detect_phone_on_smartphone zeroshot_on_smartphone phone_vs_zeroshot finetuned zeroshot

python -m src.detect report --results_dir "${DETECT_DIR}"
echo "Summary: ${DETECT_DIR}/summary.csv and summary_labels.csv; comparisons in ${DETECT_DIR}/comparisons/"
