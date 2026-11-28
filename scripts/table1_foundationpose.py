"""Table I, optional row: 5 deg 2 cm AP of FoundationPose with the exact object meshes on the REAL275 test frames that are not anchor frames, and its
camera and mug budget. Writes table1_foundationpose.csv and table1_foundationpose_budget.csv."""

import numpy as np

from peb.config import load_config, make_parser
from peb.data import load_exact_model_predictions
from peb.scoring import CAMERA, CATEGORIES, MUG, ROTATION_LIMIT_DEG, TRANSLATION_LIMIT_CM, category_ap, pose_error
from peb.tables import write_csv


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    results = load_exact_model_predictions(cfg, cfg.prediction("FoundationPose"))
    ap = category_ap(results)[1:7]
    mean = float(ap.mean())
    write_csv(args.out_dir / "table1_foundationpose.csv", [dict(method="FoundationPose", frames=len(results), **{CATEGORIES[c + 1]: float(ap[c]) for c in range(6)}, mean=mean)])
    errors = {CAMERA: [], MUG: []}
    for r in results:
        for k, j in enumerate(r["pred_gt_index"]):
            category = int(r["gt_class_ids"][j])
            if category in errors:
                errors[category].append(pose_error(r["pred_RTs"][k], r["gt_RTs"][j], category, r["gt_handle_visibility"][j]))
    budget = []
    for category, values in errors.items():
        rot = np.array([v[0] > ROTATION_LIMIT_DEG for v in values])
        trans = np.array([v[1] > TRANSLATION_LIMIT_CM for v in values])
        n = int((rot | trans).sum())
        budget.append(dict(category=CATEGORIES[category], n_objects=len(values), n_failing=n, rotation_only=int((rot & ~trans).sum()), translation_only=int((trans & ~rot).sum()),
                           both=int((rot & trans).sum()), share_rotation_involved=float(rot[rot | trans].mean()), share_translation_involved=float(trans[rot | trans].mean()),
                           median_rotation_error=float(np.median([v[0] for v in values]))))
    write_csv(args.out_dir / "table1_foundationpose_budget.csv", budget)
    print(f"frames {len(results)}, mean {mean:.2f}, camera {ap[CAMERA - 1]:.2f}")


if __name__ == "__main__":
    main()
