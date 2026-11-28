"""Table IV: handle shift d = 2 r sin(tau / 2) of the twist component alone, r the handle radius of the mug model (farthest mesh vertex with x > 0
from the y axis, in the x-z plane). Writes table4_handle_radius.csv and table4_handle_shift.csv."""

from pathlib import Path

import numpy as np

from peb.config import load_config, make_parser
from peb.data import frame_names, instance_names, iter_methods, load_predictions
from peb.matching import matched_objects
from peb.scoring import MUG, ROTATION_LIMIT_DEG
from peb.tables import write_csv


def handle_radius(nocs_root: Path, model: str) -> float:
    """Handle radius of a REAL275 test mug model in metres (see the module docstring)."""
    vertices = np.array([[float(x) for x in line.split()[1:4]] for line in open(Path(nocs_root) / "obj_models" / "real_test" / f"{model}.obj") if line.startswith("v ")])
    handle_side = vertices[vertices[:, 0] > 0]
    return float(np.sqrt(handle_side[:, 0] ** 2 + handle_side[:, 2] ** 2).max())


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    reference = load_predictions(cfg.prediction("AG-Pose"))
    radius: dict[str, float] = {}
    rows = []
    for name, results in iter_methods(cfg):
        frames = frame_names(cfg, name, results, reference)
        shifts = []
        for m in matched_objects(results):
            if m.category != MUG or m.rotation_error <= ROTATION_LIMIT_DEG:
                continue
            model = instance_names(cfg, frames[m.frame], len(results[m.frame]["gt_class_ids"]))[m.gt]
            if model not in radius:
                radius[model] = handle_radius(cfg.nocs_root, model)
            shifts.append(2 * radius[model] * np.sin(np.radians(m.twist_swing_deg[0]) / 2) * 1000)
        rows.append(dict(method=name, n_failing_mugs=len(shifts), median_shift_mm=float(np.median(shifts)), p75_shift_mm=float(np.percentile(shifts, 75))))
        print(rows[-1], flush=True)
    write_csv(args.out_dir / "table4_handle_radius.csv", [dict(model=k, radius_mm=v * 1000) for k, v in sorted(radius.items())])
    write_csv(args.out_dir / "table4_handle_shift.csv", rows)


if __name__ == "__main__":
    main()
