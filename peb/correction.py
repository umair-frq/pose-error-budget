"""M3 Correction: oracle corrections of the mug rotation, scored by re-matching or with the 3D matches held fixed."""

from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from .matching import Match
from .rotation import recompose, split
from .scoring import MATCH_IOU, MUG, match_3d, match_category, pooled_ap, pose_stage

# name -> (twist factor, swing factor) applied to the relative rotation R_gt^T R_pred = swing * twist
ORACLES = {
    "twist_0": (0.0, 1.0),
    "swing_0": (1.0, 0.0),
    "twist_0.5": (0.5, 1.0),
    "swing_0.5": (1.0, 0.5),
    "twist_0.75": (0.75, 1.0),
    "swing_0.75": (1.0, 0.75),
    "rotation_exact": (0.0, 0.0),
}


def corrected_rotation(twist_factor: float, swing_factor: float, error: Callable[[Match], Rotation] = lambda m: m.error) -> Callable[[Match], Rotation]:
    """Function giving the corrected relative rotation of a match; `error` selects the rotation that is corrected."""
    def fn(match: Match) -> Rotation:
        swing, twist = split(error(match))
        return recompose(swing, twist, swing_factor, twist_factor)
    return fn


def correct(results: list[dict], matches: list[Match], relative_rotation: Callable[[Match], Rotation], category: int = MUG) -> list[dict]:
    """Copy of the results in which the predicted rotation of every matched object of `category` is R_gt times relative_rotation(match).

    Translation and size are unchanged; frames without a changed prediction are shared with the input."""
    out, copied = list(results), set()
    for m in matches:
        if m.category != category:
            continue
        if m.frame not in copied:
            r = dict(results[m.frame])
            r["pred_RTs"] = np.array(results[m.frame]["pred_RTs"], dtype=np.float64, copy=True)
            out[m.frame] = r
            copied.add(m.frame)
        out[m.frame]["pred_RTs"][m.pred][:3, :3] = m.gt_rotation @ relative_rotation(m).as_matrix() * m.pred_scale
    return out


def matched_gt_to_pred(result: dict) -> dict[int, int]:
    """Mug ground-truth index -> index of its matched prediction (-1 if unmatched) in one frame, matching at 3D IoU 0.1."""
    mugs = [j for j, c in enumerate(result["gt_class_ids"]) if int(c) == MUG]
    if len(result["pred_RTs"]) == 0:
        return {j: -1 for j in mugs}
    gt_match, order = match_3d(result["gt_class_ids"], result["gt_RTs"], result["gt_scales"], result["gt_handle_visibility"], result["pred_class_ids"],
                               result["pred_scores"], result["pred_RTs"], result["pred_scales"], MATCH_IOU)
    return {j: (int(order[int(gt_match[j])]) if gt_match[j] >= 0 else -1) for j in mugs}


def n_changed_matches(original: list[dict], corrected: list[dict], matches: list[Match]) -> tuple[int, int]:
    """Number of mug ground-truth objects whose matched prediction changes after the correction (including matched <-> unmatched),
    and the number of matched mugs before it."""
    frames = {m.frame for m in matches if m.category == MUG}
    before = {f: matched_gt_to_pred(original[f]) for f in frames}
    n_matched = sum(1 for f in before for k in before[f].values() if k >= 0)
    changed = sum(1 for f in frames for j, k in before[f].items() if matched_gt_to_pred(corrected[f])[j] != k)
    return changed, n_matched


class FixedMatchScorer:
    """Mug 5 deg 2 cm AP with the 3D matches fixed to those of the uncorrected predictions.

    The matching at 3D IoU 0.1 is done once, which fixes the matched ground-truth objects and predictions of every frame. The pose stage
    (rotation and translation errors, one-to-one matching at 5 deg 2 cm, AP) is then run within these sets for any corrected predictions, so a
    correction changes the pose errors but never which objects and predictions are scored."""

    def __init__(self, results: list[dict]) -> None:
        self.results = results
        self.matches = [match_category(r, MUG) for r in results]

    def ap(self, corrected: list[dict]) -> float:
        """Mug AP (percent) of `corrected`, a corrected copy of the results this scorer was built from."""
        return pooled_ap([None if m is None else pose_stage(r, m, c["pred_RTs"]) for r, m, c in zip(self.results, self.matches, corrected)])
