"""Table I, optional rows: 5 deg 2 cm AP and camera budget on the CAMERA25 validation frames, for the prediction sets whose key contains CAMERA25
(mean and sd over seeds). Writes table1_camera25.csv, table1_camera25_camera_budget.csv and table1_camera25_seeds.csv."""

import numpy as np

from peb.attribution import error_budget, with_shares
from peb.config import load_config, make_parser
from peb.data import load_camera25_predictions
from peb.matching import matched_objects
from peb.scoring import CAMERA, CATEGORIES, category_ap
from peb.tables import write_csv


def ground_truth_as_predictions(results: list[dict]) -> list[dict]:
    """Copy of the results whose predictions are the ground-truth objects, each with score 1."""
    out = []
    for r in results:
        g = dict(r)
        g["pred_class_ids"], g["pred_RTs"], g["pred_scales"] = r["gt_class_ids"], r["gt_RTs"], r["gt_scales"]
        g["pred_scores"] = np.ones(len(r["gt_class_ids"]))
        out.append(g)
    return out


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    names = sorted(n for n in cfg.predictions if "CAMERA25" in n)
    if not names:
        raise SystemExit("the configuration lists no CAMERA25 predictions")
    table, budget, seed_ap, problems, checked = [], [], [], [], set()
    for name in names:
        results = load_camera25_predictions(cfg, cfg.predictions[name])
        ap = category_ap(results)[1:7]
        family = name.split("-seed")[0]
        if family not in checked:
            checked.add(family)
            if not np.all(category_ap(ground_truth_as_predictions(results))[1:7] > 99.99):
                problems.append(f"{family}: ground truth as predictions does not score 100 in every category")
        table.append(dict(method=name, frames=len(results), **{CATEGORIES[c + 1]: float(ap[c]) for c in range(6)}, mean=float(ap.mean())))
        matches = matched_objects(results)
        camera = [row for row in error_budget(matches) if row["category"] == CATEGORIES[CAMERA]][0]
        budget.append(dict(method=name, **with_shares(camera)))
        if "-seed" in name:
            seed_ap.append(np.append(ap, ap.mean()))
        print(table[-1], flush=True)
    write_csv(args.out_dir / "table1_camera25.csv", table)
    write_csv(args.out_dir / "table1_camera25_camera_budget.csv", budget)
    if len(seed_ap) > 1:
        columns = list(CATEGORIES[1:7]) + ["mean"]
        stacked = np.array(seed_ap)
        summary = [dict(statistic="mean", seeds=len(seed_ap), **dict(zip(columns, stacked.mean(0)))),
                   dict(statistic="standard deviation", seeds=len(seed_ap), **dict(zip(columns, stacked.std(0, ddof=1))))]
        write_csv(args.out_dir / "table1_camera25_seeds.csv", summary)
    if problems:
        raise SystemExit("; ".join(problems))


if __name__ == "__main__":
    main()
