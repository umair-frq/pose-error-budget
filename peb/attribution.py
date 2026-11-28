"""M1 Failure attribution: which pose component makes a matched object fail 5 deg 2 cm, per category, and the structure of camera rotation errors."""

import numpy as np

from .matching import Match
from .scoring import CAMERA, REAL275, ROTATION_LIMIT_DEG, TRANSLATION_LIMIT_CM, Dataset


def error_budget(matches: list[Match], dataset: Dataset = REAL275, rotation_limit: float = ROTATION_LIMIT_DEG,
                 translation_limit: float = TRANSLATION_LIMIT_CM) -> list[dict]:
    """Per category: matched objects, failing objects, and how many fail by rotation only, translation only, or both.

    Rotation fails above `rotation_limit` degrees, translation above `translation_limit` centimetres (5 deg and 2 cm by default)."""
    rows = []
    for c in range(1, len(dataset.categories)):
        group = [m for m in matches if m.category == c]
        rot = np.array([m.rotation_error > rotation_limit for m in group])
        trans = np.array([m.translation_error > translation_limit for m in group])
        rows.append(dict(category=dataset.categories[c], n_matched=len(group), n_failing=int((rot | trans).sum()),
                         rotation_only=int((rot & ~trans).sum()), translation_only=int((trans & ~rot).sum()), both=int((rot & trans).sum())))
    return rows


def with_shares(row: dict) -> dict:
    """Adds the share of failing objects that fail by rotation only, translation only, both, and by each component (rounded to 0.01)."""
    n = row["n_failing"]

    def share(x: int) -> float:
        return round(x / n, 2) if n else 0

    return dict(row, share_rotation_only=share(row["rotation_only"]), share_translation_only=share(row["translation_only"]), share_both=share(row["both"]),
                share_rotation_involved=share(row["rotation_only"] + row["both"]), share_translation_involved=share(row["translation_only"] + row["both"]))


def camera_rotation_failures(matches: list[Match]) -> list[Match]:
    """Matched cameras whose rotation error exceeds 5 deg."""
    return [m for m in matches if m.category == CAMERA and m.rotation_error > ROTATION_LIMIT_DEG]


def camera_failure_summary(matches: list[Match]) -> dict:
    """Counts and error sizes of failing cameras and the concentration of the error axes of the rotation-failing cameras.

    Direction concentration is the length of the mean of the unit rotation axes (0: spread evenly, 1: all about one axis)."""
    cameras = [m for m in matches if m.category == CAMERA]
    failing = [m for m in cameras if m.fails]
    rot_failing = camera_rotation_failures(matches)
    angles = np.array([m.rotation_error for m in rot_failing])
    twist_swing = np.array([m.twist_swing_deg for m in rot_failing])
    axes = np.array([m.error.as_rotvec() for m in rot_failing])
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    mean_axis = axes.mean(0)
    length = float(np.linalg.norm(mean_axis))
    row = dict(n_matched=len(cameras), n_failing=len(failing), n_rotation_failing=len(rot_failing),
               share_rotation_over_5=len(rot_failing) / len(failing),
               share_5_to_30=float((angles <= 30).mean()), share_over_90=float((angles > 90).mean()),
               median_rotation_error=float(np.median(angles)), median_twist=float(np.median(twist_swing[:, 0])),
               median_swing=float(np.median(twist_swing[:, 1])), direction_concentration=length)
    return row
