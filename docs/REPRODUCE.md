# Reproducing the paper

Four steps: get the data, get the predictions, set the paths, run.

## 1. Data
| Data | Download | Unpack to |
|---|---|---|
| REAL275 test set | [real_test.zip](http://download.cs.stanford.edu/orion/nocs/real_test.zip) | `data/NOCS/real_test/` |
| NOCS object models | [obj_models.zip](http://download.cs.stanford.edu/orion/nocs/obj_models.zip) | `data/NOCS/obj_models/` |
| NOCS detections | [segmentation results](https://drive.google.com/file/d/1hNmNRr7YRCgg-c_qdvaIzKEd2g4Kac3w/view) | `data/NOCS/segmentation_results/` |
| CAMERA25 ground truth (optional) | [deformnet_eval.zip](https://drive.google.com/file/d/1p72NdY4Bie_sra9U8zoUNI4fTrQZdbnc/view) | `data/deformnet_eval/` |

The NOCS data are for non-commercial research use ([terms](https://github.com/hughw19/NOCS_CVPR2019)); please cite the NOCS paper if you use them.

## 2. Predictions
Run each method's released checkpoint with its own test command and copy the result files to `predictions/<method>/`.

| Method | Code | Checkpoint | Test command |
|---|---|---|---|
| CleanPose | [repo](https://github.com/chrislin0621/CleanPose) (904eea2) | [weights](https://drive.google.com/file/d/1JayhnaGBPBsp-wmjGcoPF5_Nka04ETng/view) | `python test.py --config config/REAL/camera_real.yaml --test_epoch 30` |
| AG-Pose | [repo](https://github.com/Leeiieeo/AG-Pose) (bfd97ff) | [weights](https://drive.google.com/file/d/1xOTzCuQyICVptX1f1tS85T1K2AX4zbCO/view) | `python test.py --config config/REAL/camera_real.yaml --test_epoch 30` |
| DPDN (supervised) | [repo](https://github.com/JiehongLin/Self-DPDN) (5305f7b) | [weights](https://drive.google.com/file/d/1hWkbH4Z0RXQeYLxC_kOINxdTnDLtm9SX/view) | `python test.py --config config/supervised.yaml` |
| HS-Pose | [repo](https://github.com/Lynne-Zheng-Linfang/HS-Pose) (8bfc2ff) | [weights](https://drive.google.com/file/d/1TszIS5ebECVpLyEbukOhb7QhVIwPeTIM/view) | `python -m evaluation.evaluate --model_save output/models/HS-Pose_weights/eval_result --resume 1 --resume_model ./output/models/HS-Pose_weights/model.pth --eval_seed 1677483078` |

The MH6D and FoundationPose predictions are in the [v1 release](https://github.com/umair-frq/pose-error-budget/releases/tag/v1) (`pose-error-budget_predictions_v1.zip`, SHA-256 `fa857490280648e5ece3496488955dfab45f60f39201dfd2bc25f10b7a6616f2`). Unpack it into `predictions/`. MH6D was run with its released `epoch_30.pth` (seeds 0 to 4 on CAMERA25); FoundationPose (a1b694b) was given the exact mesh of each detected object. These predictions are for non-commercial research use, as FoundationPose and the NOCS data are.

Optional extra rows: HS-Pose on CAMERA25 ([weights](https://drive.google.com/file/d/1_Dcy-VXcMABihusLDVV_axibFBW-JjJF/view), add `--dataset CAMERA`) and AG-Pose on [HouseCat6D](https://sites.google.com/view/housecat6d) (`python test_housecat6d.py --config config/HouseCat6D/housecat6d.yaml --test_epoch 150`).

## 3. Paths
```
cp configs/paths.example.json configs/paths.json
```
Set `nocs_root` and one `predictions` entry per method. Relative paths are read from the configuration file's folder.

## 4. Run
```
bash scripts/run_all.sh        # Windows: scripts\run_all.ps1
```
This writes Tables I to IV to `tables/` and Figs. 2 and 3 to `figures/`. To run one result only:

| Result | Command |
|---|---|
| Table I | `python -m scripts.table1_per_category_ap` |
| Table II | `python -m scripts.table2_error_budget` |
| Table III | `python -m scripts.table3_camera_failures` |
| Table IV | `python -m scripts.table4_mug_oracles`, `table4_matched_baseline`, `table4_handle_shift` |
| Fig. 2 and Fig. 3 | `python -m scripts.fig2_error_budget`, `fig3_qualitative_examples` |
| Optional rows | `table1_foundationpose`, `table1_camera25`, `housecat6d_budget` |

Every script takes `--config` and `--out-dir` and answers `--help`.

## Prediction format
One pickle per frame, or one pickle with all frames, in the NOCS format: `gt_class_ids`, `gt_RTs`, `gt_scales`, `gt_handle_visibility`, `pred_class_ids`, `pred_scores`, `pred_RTs`, `pred_scales`. Poses are 4 x 4 with translation in metres; classes 1 to 6 are bottle, bowl, camera, can, laptop and mug. AG-Pose numbers its files by its own frame list; `configs/real275_test_frames.json` maps them to REAL275 frames.

## Notes
- Predictions are matched to ground truth at 3D IoU 0.1, as in the NOCS evaluator. A failure is a rotation error above 5° or a translation error above 2 cm; rotation about the up axis is ignored for symmetric objects.
- The mug random-axis check uses 20 seeded draws; the twist baseline uses 1,000 random axes per mug.
