"""M2 Rotation split: twist and swing of mug rotation errors, and the direction-free baseline for the twist share."""

import numpy as np
from scipy.spatial.transform import Rotation

from .data import SCENES
from .rotation import split

N_RESAMPLES = 1000  # scene resamples for intervals
N_AXES = 1000  # random axes per error angle


def percentile_interval(values: np.ndarray) -> list[float]:
    """95% interval (2.5th and 97.5th percentile)."""
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def scene_resamples(n_resamples: int, seed: int = 0) -> np.ndarray:
    """Indices of the test scenes drawn (with replacement) in each resample; shape (n_resamples, number of scenes)."""
    return np.random.default_rng(seed).integers(0, len(SCENES), (n_resamples, len(SCENES)))


def twist_exceeds_swing(rotations: Rotation) -> np.ndarray:
    """For each rotation, whether its twist angle is larger than its swing angle."""
    swing, twist = split(rotations)
    return np.asarray(twist.magnitude() > swing.magnitude())


def random_axis_rotations(angles_deg: np.ndarray, n_axes: int, rng: np.random.Generator) -> Rotation:
    """Rotations by each given angle about `n_axes` uniformly random axes; the result holds len(angles_deg) * n_axes rotations."""
    axes = rng.normal(size=(len(angles_deg), n_axes, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    return Rotation.from_rotvec((axes * np.radians(angles_deg)[:, None, None]).reshape(-1, 3))


def baseline_twist_share(angles_deg: np.ndarray, n_axes: int, rng: np.random.Generator, chunk: int = 200) -> np.ndarray:
    """For each error angle, the share of random-axis rotations of that angle whose twist exceeds their swing."""
    out = np.zeros(len(angles_deg))
    for a in range(0, len(angles_deg), chunk):
        part = angles_deg[a:a + chunk]
        out[a:a + chunk] = twist_exceeds_swing(random_axis_rotations(part, n_axes, rng)).reshape(len(part), n_axes).mean(1)
    return out


def small_angle_baseline(n: int = 200000, angle_deg: float = 1.0, seed: int = 1) -> float:
    """Twist share of random-axis rotations of a very small angle (about 0.29)."""
    axes = np.random.default_rng(seed).normal(size=(n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    return float(twist_exceeds_swing(Rotation.from_rotvec(axes * np.radians(angle_deg))).mean())


def scene_totals(values: np.ndarray, scenes: np.ndarray) -> np.ndarray:
    """Sum of `values` within each test scene."""
    return np.array([values[scenes == s].sum() for s in SCENES])


def resampled_means(values: np.ndarray, scenes: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """Mean of `values` over the objects of the scenes drawn in each resample."""
    n = scene_totals(np.ones(len(values)), scenes)
    total = scene_totals(values, scenes)
    count = n[draws].sum(1)
    ok = count > 0
    return total[draws].sum(1)[ok] / count[ok]
