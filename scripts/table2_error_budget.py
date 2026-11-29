"""Table II: error budget per category and method (M1)."""

from peb.attribution import error_budget, with_shares
from peb.config import load_config, make_parser
from peb.data import iter_methods
from peb.matching import matched_objects
from peb.scoring import MATCH_IOU
from peb.tables import write_csv

LIMITS = ((5, 2), (10, 5), (10, 2))  # rotation (deg) and translation (cm) limits


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    budget = []
    for name, results in iter_methods(cfg):
        matches = matched_objects(results)
        for rotation_limit, translation_limit in LIMITS:
            budget += [dict(method=name, match_iou=MATCH_IOU, rotation_limit_deg=rotation_limit, translation_limit_cm=translation_limit, **with_shares(row))
                       for row in error_budget(matches, rotation_limit=rotation_limit, translation_limit=translation_limit)]
        print(name, flush=True)
    write_csv(args.out_dir / "table2_error_budget.csv", budget)


if __name__ == "__main__":
    main()
