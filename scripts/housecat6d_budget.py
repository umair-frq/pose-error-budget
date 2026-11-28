"""Optional: AG-Pose on HouseCat6D, 5 deg 2 cm AP per category and error budget at 3D IoU 0.1 (key AG-Pose-HouseCat6D: folder with test_scene1 to
test_scene5). Writes housecat6d_budget.csv."""

import numpy as np

from peb.attribution import error_budget
from peb.config import load_config, make_parser
from peb.data import load_housecat6d_predictions
from peb.matching import matched_objects
from peb.scoring import HOUSECAT6D, category_ap
from peb.tables import write_csv


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    results = load_housecat6d_predictions(cfg.prediction("AG-Pose-HouseCat6D"))
    ap = category_ap(results, dataset=HOUSECAT6D)
    mean = float(ap[1:].mean())
    n_gt = np.bincount(np.concatenate([np.asarray(r["gt_class_ids"]).astype(int) for r in results]), minlength=len(HOUSECAT6D.categories))
    rows = []
    for row in error_budget(matched_objects(results, dataset=HOUSECAT6D), HOUSECAT6D):
        c = HOUSECAT6D.categories.index(row["category"])
        n = row["n_failing"]
        rotation, translation = row["rotation_only"] + row["both"], row["translation_only"] + row["both"]
        rows.append(dict(row, ap_5deg_2cm=float(ap[c]), n_gt=int(n_gt[c]), n_unmatched=int(n_gt[c]) - row["n_matched"], share_rotation_involved=rotation / n,
                         share_translation_involved=translation / n, lead="rotation" if rotation > translation else "translation" if translation > rotation else "tie"))
    write_csv(args.out_dir / "housecat6d_budget.csv", rows)
    print(f"mean 5 deg 2 cm AP {mean:.2f}; rotation leads in {sum(r['lead'] == 'rotation' for r in rows)} of {len(rows)} categories")


if __name__ == "__main__":
    main()
