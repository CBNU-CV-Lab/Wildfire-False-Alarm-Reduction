# Wildfire False-Alarm Reduction

Code, configurations, data lists, and result tables for

> D. Song and K. J. Cheoi, "Effects of Negative Data Composition and Post-Detection Verification on False Alarms in Vision-Based Wildfire Detection," *Fire* (under review).

The study compares two ways of reducing false alarms of a fire/smoke detector:
**C1** adding new negative (non-fire) training images versus duplicating existing non-fire images, and
**C3** post-detection verification (a MobileNetV3-Small verifier on detection crops) versus raising the detector confidence threshold.
**C2** is the shared alarm-evaluation framework (box-level FPs, FPPI, image-level alarm rate IAR, and FAR).

The WAE-YOLO detector (YOLOv8n with WAAMs) is **not** re-implemented here; use the public implementation at
<https://github.com/CBNU-CV-Lab/WAE-YOLO> (Ultralytics 8.4.9 patch, `configs/yolov8-waam.yaml`).
The model definition used in this study is identical to that file apart from comments.

## Not included

Model weights, original images, intermediate checkpoints, detection caches (`per_box.parquet`), and full experiment logs are not distributed.
All images come from the public datasets listed below; this repository only lists which images were used and in what order.

## Contents

| Path | Description |
|---|---|
| `train.py` | Detector training (640, batch 16, 200 epochs, SGD lr0 0.01, weight decay 5e-4, patience 30, from scratch) |
| `eval_harness.py` | Detector inference and matching; writes one per-box table per run and evaluation set (confidence 0.10 caches are used for all operating-point analyses) |
| `scripts/verify_v2/v2.py` | Verifier crop building, training (`train`), and scoring (`score`); helpers in `scripts/verify7/common.py`, `final_common.py` |
| `scripts/verify/`, `scripts/verify7/{crop_extract,train_clf,fuse_eval,rank_candidates}.py` | Verifier configuration selection (backbone, crop expansion, input representation; Tables S1 and S2): detection lists, crops, training, evaluation, ranking |
| `scripts/far_rescore.py` | C1: per-run operating point t_ref (fixed D-Fire Validation recall), IAR/FAR on each probe, paired contrasts |
| `scripts/verify_v2/c3_compare.py` | C3: method-specific operating points on D-Fire Validation (1.0 pp recall budget per class), evaluation, paired contrasts |
| `scripts/verify_v2/dv_final_261030.py` | C3 comparison with the validation TP counts of D as lower bounds (Table S13) |
| `scripts/verify_v2/c2_residual.py`, `c2_residual_cvin.py` | C2: FP error types and residual FPs |
| `scripts/hpwren_compare.py` | HPWREN pre-ignition camera-level alarm analysis |
| `scripts/verify7/latency_ch11_r5.py`, `latency_ch11_r6.py` | GPU processing-time measurement |
| `scripts/map_g2.py`, `map_g2_a5k.py` | mAP evaluation |
| `scripts/r1_*.py` | Additional analyses for the first revision |
| `scripts/gpool_*.py`, `opool_*.py`, `neg3_*.py`, `make_*.py`, `e1_alt_lists.py` | Construction of negative pools and condition lists |
| `scripts/a5k_e1alt.sh`, `scripts/chain_a5k.sh` | Job scripts used in the study (training → evaluation → confidence 0.10 caches) |
| `scripts/a6_materialize.py` | Rebuilds the list files and data YAMLs from `data/lists_public/` and your local dataset copies |
| `configs/operating_points/` | Final operating points per detector, seed, and training condition (C3), and the frozen configuration they were derived from |
| `data/lists_public/` | D-Fire fold-1 splits, added negative images for every training condition, evaluation lists (`lists_manifest.csv` gives the md5 of each original list) |
| `data/pools/` | Negative-pool manifests and exclusion records (COCO, Open Images, Wikimedia Commons) |
| `data/hpwren/` | HPWREN FIgLib pre-ignition frames used and excluded frames |
| `data/places365_realfire_120.txt` | 120 Places365 validation images judged to contain real fire or smoke (used only for the sensitivity analysis that excludes them) |
| `results/` | Run-level and summary CSVs (see `results/INDEX.md`) |
| `PROVENANCE.csv` | Source file and md5 of every copied script; `path-only edit` marks files in which server paths were replaced |

Comments and some column names are in Korean.

## Data

| Dataset | Use | Source |
|---|---|---|
| D-Fire (fold-1: train 13,776 / val 3,445 / test 4,306) | Training, validation, test | <https://github.com/gaia-solutions-on-demand/DFireDataset> |
| FASDD-UAV (validation 8,365; labels `*.clean.txt`; classes swapped 0↔1) | External evaluation | <https://doi.org/10.57760/sciencedb.j00104.00103> |
| Places365 validation (`val_256`, 36,500; volcano category excluded → 36,400) | Primary IAR evaluation | <http://places2.csail.mit.edu/download.html> |
| COCO train2017 | General-scene negatives (G) | <https://cocodataset.org/#download> |
| Open Images V7 validation | Alternative-source negatives (O) | <https://storage.googleapis.com/openimages/web/index.html> |
| Wikimedia Commons | Confusing-scene negatives (S: water, volcano, snow/ice, fog/steam) | <https://commons.wikimedia.org> (file names, categories, and licenses in `data/pools/commons/`) |
| SkyFinder | Supplementary IAR evaluation | <https://cs.valdosta.edu/~rpmihail/skyfinder/> |
| HPWREN FIgLib | Pre-ignition camera-level evaluation | <https://www.hpwren.ucsd.edu/FIgLib/> |

Class indices: D-Fire 0 = smoke, 1 = fire; FASDD 0 = fire, 1 = smoke.

Identifiers in `data/lists_public/` are `dfire/<split>/<file>`, `coco/train2017/<file>`, `openimages/validation/<id>.jpg`, `commons/<file>`, `fasdd/<file>`, and `skyfinder/<camera>/<file>`.
Training-condition names follow the run IDs: `nGc<N>` = N COCO images, `n3c<N>` = N confusing-scene images, `ndup<N>` = N duplicated D-Fire non-fire images, `nOc1000` = 1,000 Open Images, `nGr<k>x<r>` = k images repeated r times, `n3eq3600` = confusing-scene 900 × 4 categories.
The confusing-scene ladder lists (`n3c250` … `n3c3600`) are given as used; the script that produced their original order was not preserved.

## Environment

Python 3.12, PyTorch 2.5.1 (CUDA 12.1), torchvision 0.20.1, Ultralytics 8.4.9 with the WAE-YOLO patch, on NVIDIA RTX A5000 (one run per GPU).
Verifier training and scoring ran on CPU. See `requirements.txt`.

## Running order

All commands run from the repository root.

1. Install Ultralytics 8.4.9 with the WAE-YOLO patch (see the WAE-YOLO README) and `pip install -r requirements.txt`.
2. Download the datasets; keep D-Fire in its original layout `data/DFire/{train,test}/{images,labels}` (the fold-1 validation images are a subset of the official `train` folder, listed in `data/lists_public/splits/dfire_val.txt`); put Places365 `val_256` and `meta/` under `data/places365/`.
3. Rebuild the lists and YAMLs:
   ```bash
   python scripts/a6_materialize.py --dfire data/DFire --coco <coco/train2017> --openimages <openimages/validation> \
       --commons <commons_images> --fasdd <FASDD> --skyfinder <skyfinder>
   ```
4. Train one run per detector, condition, and seed (seeds 3–7 in the main results):
   ```bash
   python train.py --data data/dfire_nGc3600_g2.yaml --model <WAE-YOLO>/configs/yolov8-waam.yaml --seed 3 --name waam_dfireF1nGc3600_s3_a5k --device 0
   python train.py --data data/dfire_g2.yaml --model yolov8n.yaml --seed 3 --name v8n_dfireF1_s3_a5k --device 0
   ```
5. Write detection caches at confidence 0.10 (D-Fire Validation and Test, FASDD-UAV Validation, Places365) as in the `c10()` function of `scripts/a5k_e1alt.sh`.
6. C1: `python scripts/far_rescore.py --tag <tag>`.
7. Verifiers and C3: for each detector run, `python scripts/verify_v2/v2.py build --run <run>`, `train --run <run> --variant ext` (and `--variant in`), and `score --run <run>` (stages are listed in `scripts/verify_v2/v2_chain.sh`); then `python scripts/verify_v2/c3_compare.py run --seeds 3,4,5,6,7`.
8. Tables: scripts next to the CSVs in `results/` (for example `results/c1/c1_tables.py`, `results/c3/build_c3_12.py`).

The scripts read and write fixed relative paths (`runs/detect/runs/<run>/`, `runs/verify_v2/<run>/`, `runs/analysis_*`), as in the original study.

## License

AGPL-3.0, following Ultralytics and WAE-YOLO.
