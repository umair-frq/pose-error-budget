"""Table I: 5 deg 2 cm AP per category and method (3D matching at IoU 0.1), and the ground-truth objects left without a matched prediction.

Writes table1_per_category_ap.csv and table1_unmatched_ground_truth.csv."""

import numpy as np

from peb.config import load_config, make_parser
from peb.data import iter_methods
from peb.matching import matched_objects
from peb.scoring import CATEGORIES, category_ap
from peb.tables import write_csv


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    table, unmatched = [], []
    for name, results in iter_methods(cfg):
        ap = category_ap(results)[1:7]
        mean = float(ap.mean())
        matches = matched_objects(results)
        table.append(dict(method=name, **{CATEGORIES[c + 1]: float(ap[c]) for c in range(6)}, mean=mean))
        print(table[-1], flush=True)
        n_gt = np.bincount(np.concatenate([np.asarray(r["gt_class_ids"]).astype(int) for r in results]), minlength=7)
        n_matched = np.bincount([m.category for m in matches], minlength=7)
        unmatched += [dict(method=name, category=CATEGORIES[c], n_gt=int(n_gt[c]), unmatched=int(n_gt[c] - n_matched[c]), share=float((n_gt[c] - n_matched[c]) / n_gt[c]))
                      for c in range(1, 7)]
    write_csv(args.out_dir / "table1_per_category_ap.csv", table)
    write_csv(args.out_dir / "table1_unmatched_ground_truth.csv", unmatched)


if __name__ == "__main__":
    main()
