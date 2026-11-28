"""Table IV: mug rotation error split into twist and swing (M2), and mug AP after correcting one component (M3). Writes table4_mug_oracles.csv."""

import numpy as np

from peb.config import load_config, make_parser
from peb.correction import ORACLES, corrected_rotation, correct
from peb.data import SCENES, iter_methods_with_scenes
from peb.matching import matched_objects
from peb.rotation_split import N_RESAMPLES, percentile_interval, scene_resamples
from peb.scoring import MUG, ROTATION_LIMIT_DEG, category_ap, category_frame_stats, pooled_ap
from peb.tables import write_csv


def scene_pooled(parts: list, scenes: list[str]) -> dict[str, tuple]:
    """Per-frame mug statistics concatenated within each test scene (frames without a matched mug contribute nothing)."""
    return {s: tuple(np.concatenate([np.zeros(0)] + [p[i] for p, sc in zip(parts, scenes) if p is not None and sc == s]) for i in range(3)) for s in SCENES}


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    draws = scene_resamples(N_RESAMPLES, cfg.seed)
    rows = []
    for name, results, scenes in iter_methods_with_scenes(cfg):
        matches = matched_objects(results)
        mugs = [m for m in matches if m.category == MUG]
        twist_swing = np.array([m.twist_swing_deg for m in mugs])
        rotation_failing = np.array([m.rotation_error > ROTATION_LIMIT_DEG for m in mugs])
        twist_larger = twist_swing[:, 0] > twist_swing[:, 1]
        mug_scene = np.array([scenes[m.frame] for m in mugs])
        ap = category_ap(results)
        base_ap = float(ap[MUG])
        corrected = {k: correct(results, matches, corrected_rotation(*ORACLES[k])) for k in ORACLES}
        oracle_ap = {k: float(category_ap(corrected[k])[MUG]) for k in ORACLES}

        # twist share among rotation-failing mugs and the twist-0 minus swing-0 difference, resampling whole scenes
        stats = {"base": [category_frame_stats(r, MUG) for r in results], "twist_0": [category_frame_stats(r, MUG) for r in corrected["twist_0"]],
                 "swing_0": [category_frame_stats(r, MUG) for r in corrected["swing_0"]]}
        pooled = {k: scene_pooled(v, scenes) for k, v in stats.items()}
        share_by_scene = [np.array([twist_larger[(mug_scene == s) & rotation_failing].sum(), ((mug_scene == s) & rotation_failing).sum()]) for s in SCENES]
        shares, differences = [], []
        for d in draws:
            picked = [SCENES[i] for i in d]
            counts = np.sum([share_by_scene[i] for i in d], axis=0)
            if counts[1] > 0:  # a resample without rotation-failing mugs has no twist share
                shares.append(counts[0] / counts[1])
            base = pooled_ap([pooled["base"][s] for s in picked])
            differences.append((pooled_ap([pooled["twist_0"][s] for s in picked]) - base) - (pooled_ap([pooled["swing_0"][s] for s in picked]) - base))
        share_interval, difference_interval = percentile_interval(np.array(shares)), percentile_interval(np.array(differences))
        rows.append(dict(
            method=name, n_matched_mugs=len(mugs), n_rotation_failing=int(rotation_failing.sum()), mug_ap=base_ap,
            twist_median=float(np.median(twist_swing[:, 0])), twist_p75=float(np.percentile(twist_swing[:, 0], 75)),
            swing_median=float(np.median(twist_swing[:, 1])), swing_p75=float(np.percentile(twist_swing[:, 1], 75)),
            twist_share=float(twist_larger[rotation_failing].mean()), twist_share_low=share_interval[0], twist_share_high=share_interval[1],
            **{f"ap_{k}": v for k, v in oracle_ap.items()},
            twist_0_minus_swing_0=oracle_ap["twist_0"] - oracle_ap["swing_0"], twist_0_minus_swing_0_low=difference_interval[0], twist_0_minus_swing_0_high=difference_interval[1]))
        print(rows[-1], flush=True)
    write_csv(args.out_dir / "table4_mug_oracles.csv", rows)


if __name__ == "__main__":
    main()
