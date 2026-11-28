# PEB: Pose Error Budget

Code and expected results of PEB (pose error budget) for category-level 6D object pose estimation on REAL275: an error-budget analysis of five category-level 6D object pose estimators (CleanPose, AG-Pose, DPDN, HS-Pose, MH6D) on the REAL275 test set:
which pose component (rotation, translation, or both) makes an object fail the 5° 2 cm test, how the rotation error of mugs splits into twist and swing, and how much
average precision (AP) each component accounts for.

The code reads saved per-frame predictions of the released checkpoints and scores them with the NOCS benchmark protocol (`peb/scoring.py`). It does not train or run any model.

![Share of failing objects by rotation only, translation only or both, per category and method](docs/fig2_error_budget.png)

## Modules
| Module | File | What it does |
|---|---|---|
| M1 Failure attribution | `peb/attribution.py` | Matches predictions to ground truth (3D IoU 0.1) and counts failures (rotation above 5 deg or translation above 2 cm) by rotation only, translation only, or both. |
| M2 Rotation split | `peb/rotation_split.py` | Splits a rotation error into twist (about the object y axis) and swing; compares the twist share with an angle-matched random-axis baseline; scene bootstrap intervals. |
| M3 Correction | `peb/correction.py` | Oracle correction of the mug rotation error (twist or swing removed, halved, or exact), scored with re-matching or with the 3D matches held fixed. |

## Layout
```
peb/        library: configuration, data loading, scoring, matching, rotation helpers, M1, M2, M3
scripts/    one script per table or figure, and run_all.sh / run_all.ps1
configs/    paths.example.json, real275_test_frames.json
docs/       the figure shown above
tables/     result tables (created by the scripts)
figures/    figures (created by the scripts)
```

## Setup
Python 3.11 (tested with 3.11.16). `pip install -r requirements.txt` (versions as tested; the HS-Pose predictions were saved with numpy 2 and are read under numpy 1.23.5). The scoring, the tables and the figures run on the CPU. Producing the predictions of the five methods needs each method's own repository and GPU environment (see Inputs). On a minimal Linux installation OpenCV may need system libraries (for example `apt install libgl1`).
Optional: `pip install -e .` makes `peb` importable from anywhere (`pyproject.toml`). Environment, for example: `python3.11 -m venv .venv`, activate it, then `pip install -r requirements.txt`; or `conda create -n pose-error-budget python=3.11`, activate it, then the same pip command. The pinned numpy 1.23.5 and scipy 1.10.1 need Python 3.11 or older.

## Inputs
Download each item into the target folder (folders are relative to the repository; any location works if the configuration points to it).

Data (the folder layout the configuration expects):

| Data | Link | Folder |
|---|---|---|
| REAL275 test images, masks, meta files (`real_test.zip`) | http://download.cs.stanford.edu/orion/nocs/real_test.zip | `data/NOCS/real_test/scene_k/NNNN_color.png`, `_mask.png`, `_meta.txt` (`nocs_root`) |
| NOCS mesh models (`obj_models.zip`) | http://download.cs.stanford.edu/orion/nocs/obj_models.zip | `data/NOCS/obj_models/real_test/*.obj` |
| NOCS object detections (Mask R-CNN segmentation results) | https://drive.google.com/file/d/1hNmNRr7YRCgg-c_qdvaIzKEd2g4Kac3w/view | `data/NOCS/segmentation_results/test_trainedwithMask/results_test_scene_k_NNNN.pkl` |
| CAMERA25 ground truth (optional, in `deformnet_eval.zip`, from https://github.com/mtiandev/object-deformnet) | https://drive.google.com/file/d/1p72NdY4Bie_sra9U8zoUNI4fTrQZdbnc/view | `data/deformnet_eval/nocs_results/val` (`camera25_ground_truth`) |
| HouseCat6D (optional) | https://sites.google.com/view/housecat6d | only needed to run AG-Pose on it |

Predictions of the methods (their own repositories and checkpoints; run the test command in each repository and keep its result files):

| Method | Code and weights | Latest commit when checked | Test command | Target folder |
|---|---|---|---|---|
| AG-Pose | https://github.com/Leeiieeo/AG-Pose, checkpoint https://drive.google.com/file/d/1xOTzCuQyICVptX1f1tS85T1K2AX4zbCO/view | bfd97ff | `python test.py --config config/REAL/camera_real.yaml --test_epoch 30` | `predictions/agpose/` |
| CleanPose | https://github.com/chrislin0621/CleanPose, checkpoint https://drive.google.com/file/d/1JayhnaGBPBsp-wmjGcoPF5_Nka04ETng/view | 904eea2 | `python test.py --config config/REAL/camera_real.yaml --test_epoch 30` | `predictions/cleanpose/` |
| DPDN (supervised) | https://github.com/JiehongLin/Self-DPDN, models https://drive.google.com/file/d/1hWkbH4Z0RXQeYLxC_kOINxdTnDLtm9SX/view | 5305f7b | `python test.py --config config/supervised.yaml` | `predictions/dpdn/` |
| HS-Pose | https://github.com/Lynne-Zheng-Linfang/HS-Pose, weights https://drive.google.com/file/d/1TszIS5ebECVpLyEbukOhb7QhVIwPeTIM/view | 8bfc2ff | `python -m evaluation.evaluate --model_save output/models/HS-Pose_weights/eval_result --resume 1 --resume_model ./output/models/HS-Pose_weights/model.pth --eval_seed 1677483078` | `predictions/hspose/` |
| MH6D | https://github.com/CNJianLiu/MH6D, weights (`epoch_30.pth`) https://drive.google.com/file/d/1GADDsyOaz8wV2CDe-tykNWTR1-oAWrtq/view | 09eb6f1 | `python test.py --config config1/3MH_sys.yaml` | release asset (below), or `predictions/mh6d/` |
| HS-Pose on CAMERA25 (optional) | weights https://drive.google.com/file/d/1_Dcy-VXcMABihusLDVV_axibFBW-JjJF/view | 8bfc2ff | `python -m evaluation.evaluate --model_save output/models/HS-Pose_CAMERA25_weights/eval_result --resume 1 --resume_model ./output/models/HS-Pose_CAMERA25_weights/model.pth --eval_seed 1678917637 --dataset CAMERA` | `predictions/hspose_camera25/pred_result.pkl` |
| AG-Pose on HouseCat6D (optional) | as above | bfd97ff | `python test_housecat6d.py --config config/HouseCat6D/housecat6d.yaml --test_epoch 150` | `predictions/agpose_housecat6d/` with `test_scene1` to `test_scene5` |

The versions are the latest commits of the repositories at the time these links were checked; none of them publishes releases. The third-party code and data keep their own terms; check them before use. The NOCS data (REAL275, CAMERA25) are for non-commercial use under the terms stated at https://github.com/hughw19/NOCS_CVPR2019, which also asks users of the data to cite the NOCS paper. FoundationPose (NVIDIA) is licensed for non-commercial research or evaluation use only. The predictions in the release asset are derived from both and are provided for non-commercial research use.

## Input format
A prediction set is one pickle per frame (`results_*.pkl`), one pickle holding the list of all frames (HS-Pose `pred_result.pkl`), or a predictions-only file (below). Each frame is a dict with
`gt_class_ids` (n,), `gt_RTs` (n, 4, 4), `gt_scales` (n, 3), `gt_handle_visibility` (n,), `pred_class_ids` (m,), `pred_scores` (m,), `pred_RTs` (m, 4, 4) and `pred_scales` (m, 3), in the NOCS convention (the upper-left 3 x 3 block of a pose is scale times rotation, translations in metres, class ids 1 to 6: bottle, bowl, camera, can, laptop, mug).
AG-Pose result files are numbered in the order of the test script's frame list, not by REAL275 frame; `configs/real275_test_frames.json` gives the frame name of each AG-Pose result file. The scripts use it to assign frames to test scenes, and find the same frames in the other methods' results through their ground truth. CleanPose result files carry the frame name.

## Predictions
The predictions of CleanPose, AG-Pose, DPDN and HS-Pose on REAL275, of HS-Pose on CAMERA25 and of AG-Pose on HouseCat6D come from the official checkpoints (see Inputs). The MH6D predictions on REAL275 and CAMERA25 and the FoundationPose predictions on REAL275 were generated for this analysis and are provided as a release asset:

| | |
|---|---|
| File | `pose-error-budget_predictions_v1.zip` (23.9 MB) |
| URL | https://github.com/umair-frq/pose-error-budget/releases/download/v1/pose-error-budget_predictions_v1.zip |
| SHA-256 | `fa857490280648e5ece3496488955dfab45f60f39201dfd2bc25f10b7a6616f2` |
| Unpack into | `predictions/` (creates `mh6d_real275/`, `mh6d_camera25_seeds/` and `foundationpose/`; `MANIFEST.txt` describes the files) |

The files hold predictions only; the scoring reads the ground truth from your own downloads (the NOCS segmentation results, and `nocs_results/val` of `deformnet_eval.zip` for CAMERA25). Check the download with `sha256sum pose-error-budget_predictions_v1.zip` (PowerShell: `Get-FileHash pose-error-budget_predictions_v1.zip`).

How they were made: MH6D with the released checkpoint `epoch_30.pth` and its own `test.py` pipeline (REAL275 with the NOCS detections; CAMERA25 validation frames with the Mask R-CNN detections of `deformnet_eval.zip`, 8 DataLoader workers, seeds 0 to 4). FoundationPose (commit a1b694b) with the exact object meshes: each NOCS detection that overlaps a ground-truth object of the same class (mask IoU of at least 0.5) is registered against the mesh of that object, given its mask and the depth image; the first frame of each object in a scene is skipped.

## Configuration
Copy `configs/paths.example.json` to `configs/paths.json` and set the paths (relative paths are relative to the configuration file):
`seed` (random seed of the resampling analyses), `nocs_root`, `camera25_ground_truth` (CAMERA25 only), `frame_map`, and `predictions` with one entry per method.
Run the scripts from the repository root with `python -m scripts.<name>`. Every table and figure script takes `--config FILE` (default `configs/paths.json`) and `--out-dir DIR` (default `tables`) and answers `--help`; the two figure scripts also take `--figures-dir`.

## Reproducing the tables and figures
| Output | Command | Files written |
|---|---|---|
| Table I, AP per category | `python -m scripts.table1_per_category_ap` | `tables/table1_per_category_ap.csv`, `tables/table1_unmatched_ground_truth.csv` |
| Table II, error budget | `python -m scripts.table2_error_budget` | `tables/table2_error_budget.csv` |
| Table III, camera failures | `python -m scripts.table3_camera_failures` | `tables/table3_camera_failures.csv` |
| Table IV, mug twist, swing and oracles | `python -m scripts.table4_mug_oracles` | `tables/table4_mug_oracles.csv` |
| Table IV, direction-free baseline, random-axis and fixed-match oracles | `python -m scripts.table4_matched_baseline` | `tables/table4_matched_baseline.csv`, `tables/table4_random_axis_oracle.csv`, `tables/table4_fixed_match_oracles.csv`, `tables/table4_large_swing.csv` |
| Table I, extra row (optional): FoundationPose with exact meshes | `python -m scripts.table1_foundationpose` | `tables/table1_foundationpose.csv`, `tables/table1_foundationpose_budget.csv` |
| Table I, extra rows (optional): CAMERA25 | `python -m scripts.table1_camera25` | `tables/table1_camera25.csv`, `tables/table1_camera25_camera_budget.csv`, `tables/table1_camera25_seeds.csv` |
| Table IV, handle shift of the twist component | `python -m scripts.table4_handle_shift` | `tables/table4_handle_radius.csv`, `tables/table4_handle_shift.csv` |
| HouseCat6D budget, AG-Pose (optional) | `python -m scripts.housecat6d_budget` | `tables/housecat6d_budget.csv` |
| Fig. 2, error budget | `python -m scripts.fig2_error_budget` (after Table II) | `figures/fig2_error_budget.pdf`, `.png` |
| Fig. 3, qualitative examples | `python -m scripts.fig3_qualitative_examples` | `figures/fig3_qualitative_examples.pdf`, `.png` |

`bash scripts/run_all.sh` (or `scripts\run_all.ps1`) runs the six REAL275 tables and the two figures; the optional scripts (FoundationPose, CAMERA25, HouseCat6D) are run separately to reproduce the additional rows of Table I and the HouseCat6D results, because they need their own predictions. Figure 1 of the paper is a diagram and is not produced here.


## Use PEB on your own method
1. Save the results of your method on the REAL275 test frames like those of the five methods (one `results_*.pkl` per frame, or one pickle holding all frames): `gt_class_ids`, `gt_RTs`, `gt_scales`, `gt_handle_visibility`, `pred_class_ids`, `pred_scores`, `pred_RTs`, `pred_scales`.
2. Add `"MyMethod": "../predictions/mymethod"` under `predictions` in `configs/paths.json`, and add `"MyMethod"` to `METHODS` in `peb/data.py`.
3. Run `python -m scripts.table2_error_budget`, `python -m scripts.table4_mug_oracles` and `python -m scripts.table4_matched_baseline`; the rows of your method appear next to those of the five methods in the CSV files.
Table I and Fig. 2 are laid out for the five methods (fixed rows and labels); do not run them for a new method.

## Expected results
Table I, 5° 2 cm AP (%) per category:

| Method | bottle | bowl | camera | can | laptop | mug | Mean |
|---|---|---|---|---|---|---|---|
| CleanPose | 75.8 | 92.9 | 2.8 | 85.6 | 68.9 | 43.4 | 61.6 |
| AG-Pose | 72.8 | 93.8 | 1.4 | 80.7 | 59.9 | 34.6 | 57.2 |
| DPDN | 47.3 | 86.9 | 0.2 | 62.9 | 61.7 | 20.8 | 46.6 |
| HS-Pose | 42.5 | 92.1 | 2.7 | 70.8 | 46.0 | 24.5 | 46.4 |
| MH6D | 40.5 | 85.0 | 0.0 | 48.8 | 52.7 | 14.3 | 40.2 |

Table I, extra rows (5° 2 cm AP, %):

| Method | bottle | bowl | camera | can | laptop | mug | Mean |
|---|---|---|---|---|---|---|---|
| FoundationPose | 63.3 | 91.8 | 10.8 | 32.5 | 58.0 | 47.8 | 50.7 |
| HS-Pose (CAMERA25) | 79.7 | 99.1 | 55.8 | 99.3 | 73.4 | 37.7 | 74.2 |
| MH6D (CAMERA25), mean ± sd over 5 seeds | 77.7 ± 0.31 | 95.1 ± 0.15 | 41.7 ± 0.71 | 97.1 ± 0.15 | 57.3 ± 0.34 | 45.6 ± 0.14 | 69.1 ± 0.22 |



Table II, share of failing objects (rotation only / translation only / both), 3D matching IoU 0.1:

| Method | bottle | bowl | camera | can | laptop | mug |
|---|---|---|---|---|---|---|
| CleanPose | 0.16 / 0.73 / 0.11 | 0.27 / 0.73 / 0.00 | 0.84 / 0.01 / 0.15 | 0.87 / 0.10 / 0.03 | 0.10 / 0.72 / 0.18 | 0.99 / 0.01 / 0.01 |
| AG-Pose | 0.24 / 0.71 / 0.05 | 0.16 / 0.84 / 0.00 | 0.78 / 0.02 / 0.20 | 0.88 / 0.10 / 0.02 | 0.10 / 0.77 / 0.13 | 0.99 / 0.00 / 0.01 |
| DPDN | 0.65 / 0.26 / 0.09 | 0.53 / 0.46 / 0.00 | 0.80 / 0.00 / 0.20 | 0.87 / 0.07 / 0.06 | 0.19 / 0.50 / 0.32 | 0.98 / 0.01 / 0.01 |
| HS-Pose | 0.72 / 0.24 / 0.05 | 0.68 / 0.32 / 0.00 | 0.72 / 0.04 / 0.24 | 0.81 / 0.16 / 0.03 | 0.02 / 0.77 / 0.21 | 0.86 / 0.04 / 0.10 |
| MH6D | 0.64 / 0.23 / 0.12 | 0.59 / 0.39 / 0.02 | 0.68 / 0.01 / 0.31 | 0.89 / 0.02 / 0.09 | 0.07 / 0.63 / 0.29 | 0.92 / 0.01 / 0.07 |

## Definitions
- Matching and AP: greedy one-to-one matching at 3D IoU 0.1 on the boxes given by pose and size, predictions in order of decreasing score; AP is the area under the precision-recall curve of the 5 deg 2 cm test within the 3D-matched sets of each category (objects without a matched prediction are not in the recall, see `tables/table1_unmatched_ground_truth.csv`).
- Failure, twist and swing: failure is rotation error above 5 deg or translation error above 2 cm, ignoring rotation about the up axis for symmetric categories (REAL275: bottle, bowl, can, mugs without a visible handle; HouseCat6D: bottle, can, glass); the relative rotation R_gt^T R_pred is written as swing * twist, twist being the rotation about the object y axis.
- Random-axis oracle (Table IV): each rotation-failing mug gets a random axis with its own error angle, 20 seeded draws (seeds `seed` to `seed + 19`), mean and range of the twist-0 minus swing-0 AP gap; the twist-share baseline is separate and uses 1,000 random axes per mug.

## Acknowledgements
`peb/scoring.py` is adapted from the evaluation code of the NOCS benchmark (He Wang et al., MIT License, https://github.com/hughw19/NOCS_CVPR2019), through the versions released with Self-DPDN (Jiehong Lin) and MH6D (Jian Liu), all MIT licensed; its header and the `THIRD_PARTY_NOTICES` file carry their copyright notices. The five methods are
CleanPose (ICCV 2025), AG-Pose (CVPR 2024), DPDN (ECCV 2022), HS-Pose (CVPR 2023) and MH6D (IEEE TNNLS 2025); each is used through its released checkpoint and its authors' repository linked above.

This work is supported by the National Natural Science Foundation of China (62373016).

## License
MIT License, Copyright (c) 2026 Umair Farooq (see `LICENSE`). See `CITATION.cff` for how to cite.
