"""One-to-one matching of predictions to ground-truth objects and the pose errors of matched pairs."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .rotation import split, unit
from .scoring import MATCH_IOU, REAL275, ROTATION_LIMIT_DEG, TRANSLATION_LIMIT_CM, Dataset, match_3d, pose_error


@dataclass
class Match:
    """A ground-truth object and the prediction matched to it."""

    frame: int  # index of the frame in the results list
    gt: int  # index of the object in the frame's ground truth
    pred: int  # index of the prediction in the frame's predictions
    category: int
    rotation_error: float  # degrees (ignores rotation about the up axis of symmetric objects, see scoring.pose_error)
    translation_error: float  # centimetres
    gt_rotation: np.ndarray  # 3x3
    pred_rotation: np.ndarray  # 3x3
    pred_scale: float
    gt_translation: np.ndarray
    pred_translation: np.ndarray

    @property
    def error(self) -> Rotation:
        """Relative rotation R_gt^T R_pred."""
        return Rotation.from_matrix(self.gt_rotation.T @ self.pred_rotation)

    @property
    def twist_swing_deg(self) -> tuple[float, float]:
        """Twist and swing angles of the relative rotation, in degrees."""
        swing, twist = split(self.error)
        return float(np.degrees(twist.magnitude())), float(np.degrees(swing.magnitude()))

    @property
    def fails(self) -> bool:
        """Rotation error above 5 deg or translation error above 2 cm."""
        return self.rotation_error > ROTATION_LIMIT_DEG or self.translation_error > TRANSLATION_LIMIT_CM


def matched_objects(results: list[dict], match_iou: float = MATCH_IOU, dataset: Dataset = REAL275) -> list[Match]:
    """Every ground-truth object that has a matched prediction at 3D IoU `match_iou` (greedy one-to-one matching, see scoring.match_3d)."""
    out = []
    for fi, r in enumerate(results):
        if len(r["pred_RTs"]) == 0:
            continue
        gt_match, order = match_3d(r["gt_class_ids"], r["gt_RTs"], r["gt_scales"], r["gt_handle_visibility"], r["pred_class_ids"], r["pred_scores"],
                                   r["pred_RTs"], r["pred_scales"], match_iou, dataset)
        for j, category in enumerate(r["gt_class_ids"]):
            i = int(gt_match[j])
            if i < 0:
                continue
            k = int(order[i])
            rot, trans = pose_error(r["pred_RTs"][k], r["gt_RTs"][j], int(category), r["gt_handle_visibility"][j], dataset)
            rg, _ = unit(r["gt_RTs"][j])
            rp, scale = unit(r["pred_RTs"][k])
            out.append(Match(fi, j, k, int(category), float(rot), float(trans), rg, rp, scale,
                             np.asarray(r["gt_RTs"][j])[:3, 3], np.asarray(r["pred_RTs"][k])[:3, 3]))
    return out
