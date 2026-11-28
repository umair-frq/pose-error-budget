"""Table IV: direction-free baseline for the twist share (1,000 random axes per failing mug), random-axis oracle (20 seeded draws) and fixed-match oracles.
Writes table4_matched_baseline.csv, table4_random_axis_oracle.csv, table4_fixed_match_oracles.csv and table4_large_swing.csv."""

import numpy as np
from scipy.spatial.transform import Rotation

from peb.config import load_config, make_parser
from peb.correction import ORACLES, FixedMatchScorer, corrected_rotation, correct, n_changed_matches
from peb.data import iter_methods_with_scenes
from peb.matching import matched_objects
from peb.rotation_split import N_AXES, N_RESAMPLES, baseline_twist_share, percentile_interval, resampled_means, scene_resamples, small_angle_baseline
from peb.scoring import MUG, ROTATION_LIMIT_DEG, category_ap, category_frame_stats, pooled_ap
from peb.tables import write_csv

FIXED_MATCH_ORACLES = ("twist_0", "swing_0", "rotation_exact", "twist_0.5", "swing_0.5")
N_RANDOM_DRAWS = 20  # random-axis draws per method


def mug_ap(results: list[dict]) -> float:
    """5 deg 2 cm AP of the mug category (percent)."""
    return pooled_ap([category_frame_stats(r, MUG) for r in results])


def main() -> None:
    args = make_parser(__doc__).parse_args()
    cfg = load_config(args.config)
    draws = scene_resamples(N_RESAMPLES, cfg.seed)
    baseline_rows, random_rows, fixed_rows, swing_rows, problems = [], [], [], [], []
    small = small_angle_baseline(seed=cfg.seed + 1)
    if abs(small - 0.29) > 0.02:
        raise SystemExit(f"the baseline for a very small angle is {small:.3f}, not close to 0.29")
    for name, results, scenes in iter_methods_with_scenes(cfg):
        ap = category_ap(results)
        matches = matched_objects(results)
        failing = [m for m in matches if m.category == MUG and m.rotation_error > ROTATION_LIMIT_DEG]
        angles = np.array([np.degrees(m.error.magnitude()) for m in failing])
        twist_swing = np.array([m.twist_swing_deg for m in failing])
        observed = (twist_swing[:, 0] > twist_swing[:, 1]).astype(float)
        failing_scene = np.array([scenes[m.frame] for m in failing])

        baseline = baseline_twist_share(angles, N_AXES, np.random.default_rng(cfg.seed))
        observed_resampled, baseline_resampled = resampled_means(observed, failing_scene, draws), resampled_means(baseline, failing_scene, draws)
        observed_interval, baseline_interval = percentile_interval(observed_resampled), percentile_interval(baseline_resampled)
        difference_interval = percentile_interval(observed_resampled - baseline_resampled)
        baseline_rows.append(dict(method=name, n_failing_mugs=len(failing), observed=float(observed.mean()), observed_low=observed_interval[0],
                                  observed_high=observed_interval[1], baseline=float(baseline.mean()), baseline_low=baseline_interval[0],
                                  baseline_high=baseline_interval[1], difference=float(observed.mean() - baseline.mean()),
                                  difference_low=difference_interval[0], difference_high=difference_interval[1], twist_larger_than_baseline=bool(difference_interval[0] > 0)))

        # random-axis oracle: the same error angles about random axes, N_RANDOM_DRAWS draws
        real = {k: mug_ap(correct(results, matches, corrected_rotation(*ORACLES[k]))) for k in ("twist_0", "swing_0")}
        draws_ap = []
        for draw in range(N_RANDOM_DRAWS):
            rng = np.random.default_rng(cfg.seed + draw)
            random_error = {}
            for m in failing:
                axis = rng.normal(size=3)
                random_error[(m.frame, m.gt)] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(np.degrees(m.error.magnitude())))

            def error_of(m, random_error=random_error):
                """Relative rotation of a match: random-axis rotation for failing mugs, the real one otherwise."""
                return random_error.get((m.frame, m.gt), m.error)

            rand = {k: mug_ap(correct(results, matches, corrected_rotation(*ORACLES[k], error=error_of))) for k in ("twist_0", "swing_0")}
            draws_ap.append((mug_ap(correct(results, matches, error_of)), rand["twist_0"], rand["swing_0"], rand["twist_0"] - rand["swing_0"]))
        draws_ap = np.array(draws_ap)
        random_rows.append(dict(method=name, real_ap=float(ap[MUG]), real_twist_0=real["twist_0"], real_swing_0=real["swing_0"], real_gap=real["twist_0"] - real["swing_0"],
                                n_draws=N_RANDOM_DRAWS, random_ap_mean=float(draws_ap[:, 0].mean()), random_twist_0_mean=float(draws_ap[:, 1].mean()),
                                random_swing_0_mean=float(draws_ap[:, 2].mean()), random_gap_mean=float(draws_ap[:, 3].mean()), random_gap_min=float(draws_ap[:, 3].min()),
                                random_gap_max=float(draws_ap[:, 3].max())))

        # fixed-match oracles
        scorer = FixedMatchScorer(results)
        if abs(scorer.ap(results) - float(ap[MUG])) > 0.05:
            problems.append(f"{name}: fixed-match AP without correction differs from the AP with re-matching")
        for k in FIXED_MATCH_ORACLES:
            corrected = correct(results, matches, corrected_rotation(*ORACLES[k]))
            changed, n_matched = n_changed_matches(results, corrected, matches)
            fixed_rows.append(dict(method=name, oracle=k, ap_rematched=float(category_ap(corrected)[MUG]), ap_fixed=scorer.ap(corrected),
                                   n_matches_changed=changed, n_mug_matches=n_matched))
        swing_rows.append(dict(method=name, n_failing_mugs=len(failing), n_swing_over_179=int((twist_swing[:, 1] > 179).sum()), max_swing=float(twist_swing[:, 1].max())))
        print(baseline_rows[-1], random_rows[-1], swing_rows[-1], flush=True)
    for fn, rows in (("table4_matched_baseline.csv", baseline_rows), ("table4_random_axis_oracle.csv", random_rows),
                     ("table4_fixed_match_oracles.csv", fixed_rows), ("table4_large_swing.csv", swing_rows)):
        write_csv(args.out_dir / fn, rows)
    if problems:
        raise SystemExit("; ".join(problems))


if __name__ == "__main__":
    main()
