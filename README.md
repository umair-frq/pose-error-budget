# PEB: Pose Error Budget

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)

PEB diagnoses why category-level 6D pose estimators fail on REAL275. Mean AP ranks methods; PEB shows which part of the pose breaks: rotation, translation or both, for each category.

![The PEB framework: failure attribution (M1), rotation split (M2) and component correction (M3)](docs/peb_framework.png)

## What PEB does
- **Failure attribution** assigns each 5° 2 cm failure to rotation, translation or both, giving an error budget per category.
- **Rotation split** divides a rotation error into twist about the object's up axis and swing of that axis, and tests the twist share against a direction-free baseline.
- **Component correction** sets one error component to its true value and measures the AP it recovers.

PEB reads saved predictions and scores them with the NOCS protocol. It trains or runs no model, and everything runs on the CPU.

## What we found
On five recent methods:
- Cameras, cans and mugs fail through rotation and laptops through translation, in all five methods.
- Camera failures remain even with the exact object model.
- Failing mugs favor twist, which turns the handle.

## Installation
```
git clone https://github.com/umair-frq/pose-error-budget.git
cd pose-error-budget
pip install -r requirements.txt   # Python 3.11
```

## Quick start
1. Download the REAL275 test data and the NOCS detections (links in [docs/REPRODUCE.md](docs/REPRODUCE.md#inputs)).
2. Get the predictions: run the released checkpoints of CleanPose, AG-Pose, DPDN and HS-Pose (commands in [docs/REPRODUCE.md](docs/REPRODUCE.md#inputs)), and download the MH6D and FoundationPose predictions from the [v1 release](https://github.com/umair-frq/pose-error-budget/releases/tag/v1) into `predictions/`.
3. Copy `configs/paths.example.json` to `configs/paths.json` and set your paths.
4. Run `bash scripts/run_all.sh` (Windows: `scripts\run_all.ps1`). The tables appear in `tables/` and the figures in `figures/`.

## Use PEB on your own method
Save your method's results on the REAL275 test frames in the NOCS format, add your method to `configs/paths.json` and to `METHODS` in `peb/data.py`, and run `python -m scripts.table2_error_budget`. Your rows appear next to those of the five methods. The format is described in [docs/REPRODUCE.md](docs/REPRODUCE.md#input-format).

## Results
Which component makes each category fail, for five methods on REAL275:

![Share of failures by rotation only, translation only or both, per category and method](docs/error_budget_wide.png)

5° 2 cm AP (%) per category:

| Method | bottle | bowl | camera | can | laptop | mug | Mean |
|---|---|---|---|---|---|---|---|
| CleanPose | 75.8 | 92.9 | 2.8 | 85.6 | 68.9 | 43.4 | 61.6 |
| AG-Pose | 72.8 | 93.8 | 1.4 | 80.7 | 59.9 | 34.6 | 57.2 |
| DPDN | 47.3 | 86.9 | 0.2 | 62.9 | 61.7 | 20.8 | 46.6 |
| HS-Pose | 42.5 | 92.1 | 2.7 | 70.8 | 46.0 | 24.5 | 46.4 |
| MH6D | 40.5 | 85.0 | 0.0 | 48.8 | 52.7 | 14.3 | 40.2 |

Every table and figure of the paper, with its command, is listed in [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Citation
The paper is under review. Until it is published, please cite this repository (see `CITATION.cff`).

## Acknowledgements
The scoring code is adapted from the [NOCS](https://github.com/hughw19/NOCS_CVPR2019) evaluation, through the versions released with Self-DPDN and MH6D; see `THIRD_PARTY_NOTICES`. We thank the authors of CleanPose, AG-Pose, DPDN, HS-Pose and MH6D for releasing their code and checkpoints. This work is supported by the National Natural Science Foundation of China (62373016).

## License
MIT. The NOCS data and the released predictions are for non-commercial research use; see [docs/REPRODUCE.md](docs/REPRODUCE.md#inputs).
