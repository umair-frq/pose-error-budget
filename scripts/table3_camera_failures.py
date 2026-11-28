"""Table III: rotation errors of failing cameras (M1). Writes table3_camera_failures.csv."""

from peb.attribution import camera_failure_summary
from peb.config import load_config, make_parser
from peb.data import iter_methods
from peb.matching import matched_objects
from peb.tables import write_csv


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    rows = []
    for name, results in iter_methods(cfg):
        rows.append(dict(method=name, **camera_failure_summary(matched_objects(results))))
        print(rows[-1], flush=True)
    write_csv(args.out_dir / "table3_camera_failures.csv", rows)


if __name__ == "__main__":
    main()
