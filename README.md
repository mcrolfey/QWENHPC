# asbestos-vlm-hpc

Fine-tuning and evaluating a vision language model (Qwen2.5-VL-7B-Instruct,
QLoRA) for **asbestos detection** and **asbestos type identification** on
Swinburne's OzSTAR / Ngarrgu Tindebeek Slurm cluster.

> **Research question:** How does the classification performance of a
> fine-tuned vision language model differ between microscopic and ordinary
> smartphone images for asbestos detection and asbestos type identification?

| Task | Target | Answers |
|---|---|---|
| `binary` | asbestos present vs absent | `Yes` / `No` |
| `type` | material category | dataset-specific classes, below (configurable) |

The two datasets have different type classes:

| Dataset | Code | Answer the model gives | Binary |
|---|---|---|---|
| microscopic | A-AM | Amosite | asbestos |
| microscopic | A-CF | Chrysotile Fluffy | asbestos |
| microscopic | A-COF | Chrysotile and Organic Fiber | asbestos |
| microscopic | A-CP | Chrysotile Pointy | asbestos |
| microscopic | A-CRO | Crocidolite | asbestos |
| microscopic | NA-CS | Cement Sheet | non-asbestos |
| microscopic | NA-OF | Organic Fiber | non-asbestos |
| macro (smartphone, ~1000 images) | A-CRY | Chrysotile | asbestos |
| macro | A-CRY-OF | Chrysotile and Organic Fiber | asbestos |
| macro | A-CRY-OF-CS | Chrysotile, Organic Fiber and Cement Sheet | asbestos |
| macro | NA-CS | Cement Sheet | non-asbestos |

Data folders and annotations use the codes; the model is trained to answer
with the descriptive names (`configs/classes_micro.yaml`,
`configs/classes_macro.yaml`). The `*_codes.yaml` variants train on the bare
codes instead (an ablation). In this repository the macro dataset is the
`smartphone` modality.

**Consequences of different class sets:**

* **Binary detection** is defined for both datasets, so it can be compared
  directly, in-domain and cross-domain.
* **Type identification** is a 7-class task on microscopic images and a
  4-class task on macro images, so the two accuracies can't be compared
  directly. Models are therefore trained and scored on their **original
  classes**, and every evaluation also maps the type predictions onto
  **shared classes** (`configs/class_mapping_shared.yaml`):

  | Shared class | Microscopic | Macro |
  |---|---|---|
  | Chrysotile | A-CF, A-CP | A-CRY |
  | Chrysotile and Organic Fiber | A-COF | A-CRY-OF, A-CRY-OF-CS |
  | Cement Sheet | NA-CS | NA-CS |
  | *(left out)* | A-AM, A-CRO, NA-OF | – |

  Images whose true class has no shared counterpart are left out of the
  shared evaluation. A prediction of such a class (e.g. "Amosite") counts as
  `Other` and is always wrong. Probabilities are summed per shared class.
  Edit the file to change the grouping, e.g. send A-CRY-OF-CS elsewhere.
* Each run writes `predictions.csv`/`metrics.json` (original classes) and
  `predictions_shared.csv`/`metrics_shared.json` (shared classes).
  `compare` skips the type task on the original files, because the class sets
  differ, and says why. The `*_shared.json` comparisons include it.
* Cross-domain runs (micro model on macro images and the reverse) score the
  type task in the shared classes only.
* The unified model uses both configs combined (9 classes). Classes with the
  same answer text in both configs (Chrysotile and Organic Fiber, Cement
  Sheet) become one class.
* With ~1000 macro images and 15 % held out, the macro test set has ~150
  images. Confidence intervals will be wide, so report them with the scores.

## Repository layout

```
asbestos-vlm-hpc/
├── configs/
│   ├── classes_micro.yaml            # microscopic classes, answer names, aliases, drops
│   ├── classes_macro.yaml            # macro (smartphone) classes
│   ├── classes_micro_codes.yaml      # same classes, model answers with bare codes
│   ├── classes_macro_codes.yaml
│   └── class_mapping_shared.yaml     # original -> shared classes for cross-dataset comparison
├── data/README.md                    # raw data layout + preparation
├── src/
│   ├── labels.py        # LabelSpace: rename / merge / drop classes
│   ├── boxes.py         # bounding-box geometry, box-preserving tiling
│   ├── manifest.py      # manifest (JSONL) I/O
│   ├── prepare_data.py  # raw images -> manifest with specimen-grouped splits
│   ├── augment.py       # offline augmentation that keeps boxes correct
│   ├── dataset.py       # PyTorch dataset, prompts, tiling, collator
│   ├── model.py         # Qwen2.5-VL + bitsandbytes 4/8-bit + LoRA
│   ├── train.py         # Hugging Face Trainer, resumable
│   ├── evaluate.py      # metrics, confusion matrices, McNemar comparisons
│   ├── near_duplicates.py  # train vs val/test near-duplicate check (perceptual hash)
│   ├── localisation.py  # do high-scoring microscope tiles contain the annotated fibres?
│   ├── yolo_data.py     # manifest boxes -> YOLO detection dataset
│   ├── yolo_train.py    # train a YOLO detector, per-class test scores
│   ├── autolabel.py     # YOLO boxes -> LabelMe JSON to review
│   └── detect.py        # VLM object detection: box answers, prediction, mAP, comparisons
├── slurm/
│   ├── common.sh        # shared paths/modules/venv (edit once)
│   ├── augment.sh       # CPU job: offline augmentation
│   ├── train_micro.sh   # GPU job: microscopic model
│   ├── train_phone.sh   # GPU job: smartphone model
│   ├── train_unified.sh # GPU job: optional model trained on both
│   ├── train_yolo.sh    # GPU job: YOLO box detector for autolabelling macro photos
│   ├── train_detect.sh  # GPU job: VLM detection model (MODALITY=microscopic|smartphone)
│   ├── detect_evaluate.sh  # GPU job: detection predictions, models x test sets
│   ├── detect_metrics.sh   # CPU job: detection scores, comparisons, summary
│   └── evaluate.sh      # GPU job: cross-domain matrix + statistics
├── tests/               # CPU unit tests (labels, boxes, augmentation, stats)
├── requirements.txt
├── requirements-yolo.txt  # optional: Ultralytics, for autolabelling
└── README.md
```

## Experimental design

Two models are trained with identical hyper-parameters: **micro** (microscope
images, tiled) and **phone** (smartphone photos). `slurm/evaluate.sh` then
evaluates every model on every test set:

| | microscopic test | smartphone test |
|---|---|---|
| **micro model** | in-domain | cross-domain |
| **phone model** | cross-domain | in-domain |
| *(unified model)* | in-domain | in-domain |
| *(zero-shot base)* | baseline | baseline |

and runs these comparisons (`results/comparisons/*.json`):

* `micro_vs_phone` – **the main research question**: in-domain microscopic
  vs in-domain smartphone performance.
* `unified_micro_vs_phone` – one model, two image types: separates the
  effect of the *image modality* from the effect of having a different model.
* `microtest_…` / `phonetest_…` – cross-domain transfer.
* `*_vs_zeroshot` – gain from fine-tuning.

Each comparison is written twice: `<name>.json` in the original classes
(binary only when the class sets differ) and `<name>_shared.json` in the
shared classes (binary and type).

**Statistics.** McNemar's test needs paired outcomes on the *same items*.
Microscope and phone images are different images, so they are paired by
**specimen** (`sample_id`): when the same physical sample was imaged both
ways, predictions are collapsed to one per specimen and McNemar's test is run
on the specimen-level correctness (exact binomial if < 25 discordant pairs,
otherwise χ² with continuity correction). Comparisons of two models on the
same test images are always paired. When the two sets share no specimens,
the script reports Fisher's exact test instead and says so. All comparisons
include bootstrap 95 % CIs for the accuracy and macro-F1 differences, and
Holm correction across the two tasks. Per-run metrics use a *cluster*
bootstrap over specimens, so several images of one sample are not treated
as independent evidence.

**Prediction.** Instead of parsing free text, the default `--scoring full`
computes the model's log-likelihood of each permitted answer and normalises
over classes. Every image gets a valid prediction and a probability vector
(→ ROC-AUC, PR-AUC, tile aggregation). Microscope tiles are aggregated to
one prediction per image: *P(asbestos) = max over tiles* (one fibre is enough),
and the type is the asbestos class with the most probability mass across
tiles. `--scoring generate` is available for free-text baselines.

## 1. Environment setup (once, on a login node)

```bash
# Where everything big lives. On OzSTAR/NT this is normally /fred/<project>/$USER.
export SCRATCH_BASE=/scratch/$USER          # or: /fred/oz123/$USER
export PROJECT_DIR=$SCRATCH_BASE/asbestos-vlm
mkdir -p $PROJECT_DIR && cd $PROJECT_DIR
git clone <your-repo-url> asbestos-vlm-hpc
cd asbestos-vlm-hpc
mkdir -p logs

module purge
module load python/3.10 cuda/12.1           # confirm names: module spider python ; module spider cuda

python -m venv $PROJECT_DIR/venv
source $PROJECT_DIR/venv/bin/activate
export PIP_CACHE_DIR=$PROJECT_DIR/pip_cache
pip install --upgrade pip wheel
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

If you used a different `SCRATCH_BASE`, either edit the default at the top of
`slurm/common.sh` or put `export SCRATCH_BASE=...` in your `~/.bashrc`
(sbatch exports your environment to the job). If your site's module names
differ, set `MODULES="gcc/12.2.0 python/3.10.8 cuda/12.1.1"` (for example) the
same way.

**Download the model on the login node** (compute nodes usually have no
internet; jobs run with `HF_HUB_OFFLINE=1`):

```bash
export HF_HOME=$PROJECT_DIR/hf_cache
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct
```

Run the CPU unit tests:

```bash
python -m pytest -q tests
```

## 2. Data preparation

See [data/README.md](data/README.md) for the folder layout and annotation
format. In short:

```bash
export DATA_DIR=$PROJECT_DIR/data
python -m src.prepare_data --data_dir $DATA_DIR --sample_id_regex '^(S\d+)' \
    --yolo_names $DATA_DIR/names.txt
sbatch slurm/augment.sh                     # or run src.augment interactively
```

### Changing and combining classes

Label handling goes through one class config per dataset:
`configs/classes_micro.yaml` (microscopic) and `configs/classes_macro.yaml`
(macro/smartphone). Each script picks the right one for its `--modality`.
`prepare_data`, `augment` and the unified model combine both. In the Slurm
scripts they are `MICRO_CLASS_CONFIG` and `MACRO_CLASS_CONFIG`
(`slurm/common.sh`).

```yaml
classes:
  a_am:  {name: Amosite,       asbestos: true}    # key: {name = text the model answers, binary target}
  ...
  na_of: {name: Organic Fiber, asbestos: false}
aliases: {}                               # e.g. old_folder_name: a_cf  (many-to-one = merge)
drop: [unknown]
```

Class keys are the codes in lower case with `_` (`A-COF` → `a_cof`), and
folder/annotation labels are matched case-insensitively with `-`, `_` and
spaces treated alike, so folders named `A-COF/` need no aliases. The answer
names are accepted as labels too (`Chrysotile Pointy/` → `a_cp`). The
macro config also accepts the dataset's spelling `Crysotile…` through aliases.

Or from the command line of `prepare_data`, `augment`, `train` and
`evaluate predict`:

```bash
--merge a_cf,a_cp=a_c:"Chrysotile"              # combine fluffy + pointy chrysotile (key:answer text)
--rename a_am="Amosite (brown asbestos)"         # change the answer text
--drop_class na_of                               # remove a class and its images
--class_config configs/classes_micro_codes.yaml  # answer with the bare codes
```

The answer text is what the model learns to output. Descriptive names let
the model use what it already knows about these materials, while bare codes
must be learned from your data alone, so the `*_codes.yaml` configs are a
worthwhile ablation. Comparisons between runs should use the same label space.

Merging asbestos with non-asbestos classes is refused (the binary target
would be undefined). Merges and renames are applied to box labels too. The
final mapping is saved as `runs/<model>/label_space.json` and is reused
automatically during evaluation, so a model is always scored against the
classes it was trained on.

Pass training options through `sbatch`:
`sbatch slurm/train_micro.sh --merge a_cf,a_cp=a_c:Chrysotile` (with
`OUT=$RUNS_DIR/micro_merged` exported to keep runs apart).

`--scoring first_token` does not work with these classes (several answers
start with the same token, e.g. the three chrysotile classes); the default
`--scoring full` does.

### Making more data while keeping boxes correct

`src/augment.py` writes N augmented copies per training image with
albumentations, transforming image and Pascal VOC boxes together:

* **Microscopic:** flips and 90° rotations (exact for boxes), mild affine
  (rotation uses the `ellipse` box method, which keeps boxes around thin,
  rotated fibres tight), brightness/contrast, CLAHE, blur, noise. **Hue is
  never shifted**, because fibre colour helps tell the fibre types apart
  (e.g. blue crocidolite, brown amosite).
* **Smartphone:** flips, affine, perspective, lighting/colour/gamma, motion
  blur, JPEG compression.
* Boxes with less than `--min_visibility` of their area left are removed.
  `--require_boxes` throws away a copy if every box was lost.
* `--balance` gives minority classes more copies (per modality).
* Copies keep their source's `sample_id` and `split`. Only `train` is
  augmented, so there is no leakage into val/test, and evaluation ignores
  augmented records.
* `--preview N` writes box overlays to `augmented/_preview/` for checking by eye.

Microscope **tiling** (`--tile_size 512`) also adds data: each tile is its own
example, and with `--tile_label_source boxes` each tile is labelled from the
fibres inside it. Tiles from positive images that contain no annotated fibre
are dropped by default (`--empty_tile_policy drop`), because their true label
is uncertain.

## 3. Training

```bash
cd $PROJECT_DIR/asbestos-vlm-hpc
sbatch --account=oz123 slurm/train_micro.sh
sbatch --account=oz123 slurm/train_phone.sh
sbatch --account=oz123 slurm/train_unified.sh     # optional
squeue -u $USER ; tail -f logs/asb-train-micro-<jobid>.out
```

Any extra arguments go to `src/train.py` (`python -m src.train -h` lists them all):

```bash
sbatch slurm/train_micro.sh --epochs 5 --learning_rate 5e-5 --tune_vision --lora_r 32
```

* Adapters, processor, `label_space.json` and `train_config.json` are written to
  `$RUNS_DIR/<micro|phone|unified>`.
* Jobs resume from the latest checkpoint when resubmitted (`--resume auto`),
  so a 12 h walltime limit is not a problem.
* Memory: 4-bit 7B + bf16 vision tower with batch size 2 and gradient
  checkpointing uses about 20–30 GB of GPU memory. Lower `--max_pixels` or
  `--batch_size` if you run out; raise `--grad_accum` to keep the effective batch.
* `--tune_vision` also adds LoRA to the vision encoder. This is worth an
  ablation for microscope images, which are far from the pre-training data.
* Interactive debugging: `sinteractive`/`salloc --gres=gpu:1 ...`, then
  `source slurm/common.sh` and run `python -m src.train ... --max_train_samples 32 --epochs 1`.

## 4. Evaluation

```bash
sbatch --dependency=afterok:<micro_jobid>:<phone_jobid> slurm/evaluate.sh
# with the unified model and zero-shot baselines:
sbatch --export=ALL,MODELS="micro phone unified",ZERO_SHOT=1 slurm/evaluate.sh
```

Per run (`$RESULTS_DIR/<model>_on_<testset>/`):

| File | Contents |
|---|---|
| `predictions.csv` | one row per image and task: truth, prediction, class probabilities, `sample_id` |
| `tiles.csv` | tile-level probabilities (microscopic) |
| `metrics.json` | accuracy, balanced accuracy, macro/weighted precision/recall/F1, Cohen's κ, MCC, sensitivity/specificity, ROC-AUC, PR-AUC, per-class TP/FP/FN/TN, cluster-bootstrap 95 % CIs |
| `confusion_<task>.png/.csv` | confusion matrix (counts and row-normalised) |
| `per_class_<task>.csv` | per-class (one-vs-rest) precision/recall/F1 and confusion counts |
| `predictions_shared.csv`, `metrics_shared.json`, `*_type_shared.*` | the same, with the type task in the shared classes (`--class_mapping`) |

Plus `$RESULTS_DIR/comparisons/*.json` (McNemar / Fisher, CIs, Holm) and
`$RESULTS_DIR/summary.csv` (original and shared results).

Manual use:

```bash
python -m src.evaluate predict --adapter_dir $RUNS_DIR/micro --data_dir $DATA_DIR \
    --split test --modality smartphone --output_dir $RESULTS_DIR/micro_on_smartphone \
    --class_mapping configs/class_mapping_shared.yaml
python -m src.evaluate compare --a A/predictions.csv --b B/predictions.csv \
    --name_a micro --name_b phone --task both --output cmp.json
```

### Re-combining microscope tile predictions (binary)

A microscope image is judged from many tiles (~60 for large micrographs).
`predict` combines them with `--aggregate max` (positive if any tile is), which
can turn a few false-alarm tiles into many false-positive images.
`reaggregate` tries other rules on the saved tile scores (`tiles.csv`) without
the GPU: mean, quantiles, mean of the top-k tiles, and fraction of tiles above a
cut-off. It picks the rule and decision threshold with the best balanced
accuracy **on the validation split**, then reports the test result:

```bash
# once: tile scores for the validation split (folders get a _val suffix)
sbatch --export=ALL,MODELS=micro,TESTSETS=microscopic,SPLIT=val,SCORING=first_token slurm/evaluate.sh
# seconds, on the login node
python -m src.evaluate reaggregate --test_dir $RESULTS_DIR/micro_on_microscopic \
    --val_dir $RESULTS_DIR/micro_on_microscopic_val
```

It writes `reaggregate_rules.csv` (every rule, with validation and test
scores), `reaggregate.json` (the chosen rule, threshold and test metrics with
CIs) and `predictions_reaggregated.csv` (usable with `compare`). Without
`--val_dir` the choice is made on the test set, which is only for exploration
because it overstates the test score.

### Asbestos type (multi-class)

Both models are trained on the type task as well (`--task both`). The type answers
share first tokens ("Chrysotile ..."), so they need `--scoring full`, which costs one
forward pass per class. For microscope images that is too slow on every tile, so
`--tiles_from` scores only the top `--top_tiles` (default 5) tiles of each image, as
ranked by an earlier binary run. `--binary_from` makes the type prediction use that
run's validated asbestos / non-asbestos decision, so the type result only adds the
subtype choice. Run it in its own folder with `OUT_SUFFIX`:

```bash
R=$RESULTS_DIR
sbatch --export=ALL,MODELS=micro,TESTSETS=microscopic,OUT_SUFFIX=_type,EVAL_ARGS="--task type --tiles_from $R/micro_on_microscopic --binary_from $R/micro_on_microscopic/predictions_reaggregated.csv" slurm/evaluate.sh
```

`metrics.json` then has `type` (all classes, detection errors included) and
`type_asbestos_only` (truly asbestos images, choosing among the asbestos classes
only: type identification on its own). `metrics_shared.json` re-scores the type task
in the shared classes of `configs/class_mapping_shared.yaml`, which makes microscope
and macro comparable (`compare --pair_on none` on the two `predictions_shared.csv`).

**Rare classes.** With `--balance` every class is sampled equally often, so the few
tiles of a rare class (amosite has 26 microscope images) are repeated hundreds of
times and can be memorised; and validation loss, dominated by the common classes,
then picks a checkpoint that has given up on the rare ones. Three options help:

* `--balance_power 0.5` samples each class in proportion to the square root of its
  size: rare classes are still favoured, but repeated far less.
* `--select_on balanced_loss` chooses the checkpoint (and stops early) on the
  validation loss averaged per class (`eval_balanced_loss` in the logs), so a rare
  class counts as much as a common one.
* More distinct rare-class images: `src.augment --only_classes a_am a_cro a_cof`
  makes synthetic copies of those classes only, and `--append` keeps the synthetic
  images already in the input manifest. `--image_format jpg` keeps large micrographs
  small on disk.

Balancing and synthetic copies change how often the model sees each class, and it
learns that mix as a prior: after 20 copies of a rare class it names that class far
too often. `evaluate retype` undoes this without a GPU. It rebuilds the run's
training mix from `train_config.json`, reweights each image's class probabilities by
target / training share, and decides the type again within the same
asbestos / non-asbestos branch. `--target uniform` aims at balanced accuracy,
`--target natural` at plain accuracy:

```bash
python -m src.evaluate retype --run_dir $R/micro_type_rare_aug_on_microscopic_type \
    --train_dir $RUNS/micro_type_rare_aug --target uniform --class_mapping configs/class_mapping_shared.yaml
```

### Checking for near-duplicates across splits

Splits are per image unless a specimen id is given, so photos of the same
specimen can sit in both training and test, which inflates test scores. This
check hashes every training and evaluation image (64-bit perceptual hash, under
all flips and 90-degree rotations) and finds each evaluation image's closest
training image. With `--predictions` it also reports test accuracy separately
for images with and without a near-duplicate in training:

```bash
# CPU only; about a minute for the macro set on the login node
python -m src.near_duplicates --data_dir $DATA_DIR --modality smartphone \
    --output_dir $RESULTS_DIR/near_duplicates_smartphone \
    --predictions $RESULTS_DIR/phone_aug_on_smartphone/predictions_reaggregated.csv
```

It writes `near_duplicates.csv` (every evaluation image, its closest training
image and the Hamming distance out of 64), `summary.json` and side-by-side
`previews/` of the closest pairs. Distances of 0-4 are usually the same photo
and 5-10 the same scene; check the previews to set `--threshold` (default 10).
For the microscope set (~13,000 images) run it in a CPU job with `--workers 8`.

To remove the overlap, `--regroup` rebuilds the splits of one modality so that
near-duplicates (chained, within `--threshold`) share a `sample_id` and a split.
Other modalities keep their splits; augmented records are left out, so re-run
`src.augment` on the new manifest with a new `--out_subdir`:

```bash
python -m src.near_duplicates --data_dir $DATA_DIR --modality smartphone --threshold 4 \
    --output_dir $RESULTS_DIR/near_duplicates_smartphone_regroup --regroup manifest_grouped.jsonl
```

The log reports the groups, the new split sizes per class and the number of
near-duplicate pairs still crossing a split (should be 0). Models trained on the
old splits must be retrained and evaluated with `MANIFEST` pointing to the new
manifest, because their test set changes.

### Checking where the microscope model looks

Image accuracy does not show whether the model calls an image asbestos because of
the fibres. `src.localisation` checks the saved tile scores (`tiles.csv`) against the
bounding boxes, on the login node in under a minute, without retraining:

```bash
python -m src.localisation --run_dir $RESULTS_DIR/micro_on_microscopic \
    --manifest $DATA_DIR/manifest.jsonl --class_config configs/classes_micro.yaml --previews 20
```

Tiles holding at least 30% of an asbestos box count as fibre tiles (the training
rule). It reports the tile AUC of fibre tiles against tiles of non-asbestos images;
the within-image AUC of fibre against empty tiles in asbestos images (the
localisation measure, since it ignores differences between images); and a pointing
game: how often an image's top tile overlaps a box, against picking a tile at random.
Results go to `<run_dir>/localisation/`; `previews/` shows the tile scores in red,
the boxes in green and the top tile in yellow.

### YOLO autolabelling of macro photos

A YOLO detector trained on the existing LabelMe boxes pre-labels new macro photos,
so they only need checking and correcting in LabelMe. The splits are the
near-duplicate grouped ones (`manifest_grouped.jsonl`), so its test scores are not
inflated by near-copies.

Once, on the login node (compute nodes have no internet):

```bash
pip install -r requirements-yolo.txt
export YOLO_CONFIG_DIR=$PROJECT_DIR/.ultralytics   # must exist, or Ultralytics ignores it
mkdir -p $YOLO_CONFIG_DIR
python -m src.yolo_train --setup --weights_dir $PROJECT_DIR/weights --model yolo11m.pt
```

`--setup` downloads the starting weights, the small model Ultralytics uses for its
mixed-precision check, and its plotting font. Then train (exports the dataset first):

```bash
sbatch --account=oz460 --partition=milan-gpu slurm/train_yolo.sh
```

`YOLO_CLASS_MODE` picks the classes: `type` (default, the four macro classes),
`binary` (asbestos / non-asbestos) or `object` (one "material" class: where, not
what). The run folder (`$RUNS_DIR/yolo_macro_<mode>`) holds `weights/best.pt`,
`test_metrics.json` and `test_per_class.csv` (precision, recall, mAP50, mAP50-95
per class on the test split).

Check the labeller on the test photos, which already have human boxes; the JSON go
to `--out_dir`, and the image class implied by the predicted boxes (the same
largest-asbestos-box rule used for the training labels) is compared with the label:

```bash
python -m src.autolabel --weights $RUNS_DIR/yolo_macro_type/weights/best.pt     --manifest $DATA_DIR/manifest_grouped.jsonl --data_dir $DATA_DIR --split test     --out_dir $RESULTS_DIR/autolabel_test
```

Label new photos (one LabelMe JSON next to each image; an existing JSON is never
replaced unless `--overwrite`):

```bash
python -m src.autolabel --weights $RUNS_DIR/yolo_macro_type/weights/best.pt --images /path/to/new_photos
```

Box labels use the spelling of the existing annotations, so corrected files import
with `prepare_data --macro_dir` like hand-made ones. Each box's description holds
its confidence (`auto 0.87`). `review.csv` lists the photos least certain first
(no box, then lowest box confidence). `--conf` sets the lowest confidence kept:
lower it to miss fewer boxes, at the cost of more to delete. Runs on CPU too, slowly.

The export warns about photos whose EXIF orientation turns them by 90°: LabelMe
draws boxes on the turned photo, but the macro importer clipped boxes to the stored
size, so their boxes may be cut short. `export_summary.json` lists them.

## 5. Object detection with the VLM (bounding boxes)

The same experiment, with the model asked to **locate** the annotated objects instead
of classifying the image: a micro and a macro detection model (`--task detect`), the
zero-shot base model, every model on both test sets, and the same comparisons. The
model answers in Qwen2.5-VL's own grounding format, a JSON list of
`{"bbox_2d": [x1, y1, x2, y2], "label": "<class name>"}`, with coordinates in the
resized image it sees. Microscope images are tiled as before (512 px, 10% overlap);
boxes from overlapping tiles are mapped back to the image and duplicates merged.

```bash
# train (same QLoRA recipe as the classifiers; resubmit to resume)
sbatch --account=oz460 --partition=milan-gpu --gres=gpu:a100:1 --export=ALL,MODALITY=microscopic slurm/train_detect.sh
sbatch --account=oz460 --partition=milan-gpu --gres=gpu:a100:1 --export=ALL,MODALITY=smartphone  slurm/train_detect.sh
# predict: models x test sets + zero-shot, split over 4 GPUs, then score on the CPU
sbatch --account=oz460 --partition=milan-gpu --gres=gpu:a100:1 --array=0-3 slurm/detect_evaluate.sh
sbatch --account=oz460 --dependency=afterok:<array_jobid> slurm/detect_metrics.sh
```

* **Training data.** Microscope: up to 4 tiles with boxes per image plus 1 tile without
  boxes (answer `[]`), 1 epoch. The boxes do not mark every fibre, so tiles without
  boxes may hold fibres; that is why there are few of them. Macro: whole photos, up
  to 3 epochs. Synthetic copies in the manifest are used for training, never testing.
* **Test images.** Every tile of a microscope image needs a generated answer, so by
  default a seeded, class-stratified subset of `MICRO_MAX_IMAGES=300` microscope test
  images is used (0 = all). All macro test images are used.
* **Box confidence.** Generation gives no score per box; each box gets the geometric
  mean probability of the tokens that wrote it. It only ranks boxes for AP.
* **Scores** (`$RESULTS_DIR/detect/<model>_on_<testset>/metrics.json`): AP at IoU 0.5
  (mAP50) and 0.5:0.95, and precision / recall / F1 at IoU 0.5, in four views: `any`
  (class-agnostic), `binary` (asbestos / non-asbestos boxes), `type` (original classes,
  in-domain only) and `shared` (`configs/class_mapping_shared.yaml`, for micro vs macro
  and cross-domain). 95% intervals come from a bootstrap over specimens.
  `predictions.csv` turns the boxes into an image decision (any asbestos box =
  asbestos found), in the classification format, so the two can be compared.
  `previews/` shows annotations in green and predictions in red.
* **Comparisons** (`comparisons/*.json`): mAP50 and P/R/F1 differences with bootstrap
  CIs and p-values, paired by specimen when two runs share test images (cross-domain,
  vs zero-shot), unpaired for micro vs macro; Holm correction across views. The
  `*_image_level.json` files use McNemar / Fisher on the image decision.
* **Incomplete boxes.** Microscope annotations do not mark every fibre, so a correct
  box on an unboxed fibre counts as a false positive: precision and mAP are lower
  bounds there. Recall is not affected.
* **Fibre-friendly scores.** Fibres are thin and often diagonal, so their boxes are
  mostly empty and a slightly shorter or shifted box falls below IoU 0.5; tiling also
  cuts long fibres into pieces. So every view also reports mAP at IoU 0.25 and 0.1,
  the **hit** rule (at least half of the smaller box lies inside the other, and the
  areas differ at most 10×; one-to-one, as for AP), **on-fibre precision** (boxes that
  hit any annotated box of their class, several pieces of one fibre all count) and
  **covered recall** (annotated boxes hit by at least one box). Everything is repeated
  with **tile pieces stitched** (`views_stitched`, `*_stitched` files): same-class boxes
  from different tiles that each touch their tile's edge and touch each other (8 px)
  become one box.
* **Do the box labels agree with the class labels?** `box_label_agreement`: for boxes
  that landed on an annotated object (IoU ≥ 0.5, or the hit rule), how often the
  predicted class equals the annotated class, with a confusion table
  (`scored/box_labels_<view>_<rule>.csv`). `image_level_from_boxes`: the image's class
  read off its boxes (summed confidence per class; an asbestos class wins if any
  asbestos box is present) against the image's class label, in the binary, type and
  shared views. The same rule applied to the **annotated** boxes gives the ceiling,
  i.e. how well the box labels agree with the image labels in the data itself. Image
  classes are written to `predictions.csv` (task `type`) and `predictions_shared.csv`
  and compared with McNemar / Fisher (`comparisons/*_image_type*.json`).
  `summary.csv` holds the box scores (raw and stitched), `summary_labels.csv` the
  label agreement.

## Notes and caveats

* **Confounds.** The micro and phone models differ in data size and class
  balance as well as modality. Report class counts per modality, and use the
  unified model and the specimen-paired comparison to support claims about
  the modality itself.
* **Prompts mention the image type** (`microscope image` / `smartphone
  photograph`). Use `--no_modality_hint` for an ablation.
* **Threshold.** Binary decisions use P(asbestos) ≥ 0.5 by default
  (`--threshold`). For a safety screening tool you may prefer a threshold
  chosen on the validation set for high sensitivity. Report how it was chosen.
* **Cluster specifics.** The `#SBATCH --account`, partition, module names and
  storage paths follow the conventions you gave. Check them against the
  current Swinburne HPC documentation (for example, project storage on
  OzSTAR is `/fred/<project>`, and node-local disk is requested with `--tmp`
  and used through `$JOBFS`; set `STAGE_TO_JOBFS=1` to copy data there).
