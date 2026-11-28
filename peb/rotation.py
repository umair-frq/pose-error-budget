"""Rotation helpers: pose normalisation and the swing-twist split about the object y axis."""

import numpy as np
from scipy.spatial.transform import Rotation


def unit(rt: np.ndarray) -> tuple[np.ndarray, float]:
    """Rotation matrix and scale of a 4x4 pose whose upper-left block is scale * rotation."""
    scale = float(np.cbrt(np.linalg.det(rt[:3, :3])))
    return rt[:3, :3] / scale, scale


def split(rotation: Rotation) -> tuple[Rotation, Rotation]:
    """Swing and twist of a rotation, rotation = swing * twist.

    Twist is the rotation about the object y axis (NOCS up axis); swing is the remainder. Accepts a single rotation or a stack of rotations."""
    q = rotation.as_quat()
    twist_q = np.zeros_like(q)
    twist_q[..., 1], twist_q[..., 3] = q[..., 1], q[..., 3]
    norm = np.linalg.norm(twist_q, axis=-1, keepdims=True)
    twist_q = np.where(norm > 1e-12, twist_q / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    twist = Rotation.from_quat(twist_q)
    swing = Rotation.from_matrix(rotation.as_matrix() @ twist.inv().as_matrix())
    return swing, twist


def recompose(swing: Rotation, twist: Rotation, swing_factor: float = 1.0, twist_factor: float = 1.0) -> Rotation:
    """Rotation with the swing angle and the twist angle scaled by the given factors (0 removes the component)."""
    return Rotation.from_rotvec(swing.as_rotvec() * swing_factor) * Rotation.from_rotvec(twist.as_rotvec() * twist_factor)
