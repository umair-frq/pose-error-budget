"""Scoring of category-level 6D pose predictions: 3D IoU matching, rotation and translation errors, and average precision (AP) at 5 deg 2 cm.

Adapted from the evaluation code of the NOCS benchmark (https://github.com/hughw19/NOCS_CVPR2019), through the versions distributed with
DPDN and MH6D. The matching, pose-error and AP functions are the same in the DPDN and MH6D versions; the 3D IoU follows the MH6D version, which
takes the extents of the posed boxes along the right axis. All three are under the MIT License; each keeps its own copyright notice, listed here
together with the license text:

    Copyright (c) 2019 He Wang, Srinath Sridhar, Jingwei Huang, Julien Valentin, Shuran Song, Leonidas J. Guibas from Stanford, Google, Princeton and FAIR (NOCS)
    Copyright (c) 2022 Jiehong (Self-DPDN)
    Copyright (c) 2023 Jian Liu (MH6D)

    Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files
    (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge,
    publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so,
    subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
    FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
    WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Dataset:
    """Category list and symmetry rules of a dataset."""

    categories: tuple
    up_axis_symmetric: tuple  # categories whose rotation about the object y axis is not scored
    mug_handle_rule: bool = False  # mugs without a visible handle are also symmetric about the y axis

    def symmetric(self, name: str, handle_visibility: int) -> bool:
        """Whether rotation about the object y axis is not scored for an object of this category."""
        return name in self.up_axis_symmetric or (self.mug_handle_rule and name == "mug" and handle_visibility == 0)


REAL275 = Dataset(("BG", "bottle", "bowl", "camera", "can", "laptop", "mug"), ("bottle", "bowl", "can"), mug_handle_rule=True)
HOUSECAT6D = Dataset(("BG", "box", "bottle", "can", "cup", "remote", "teapot", "cutlery", "glass", "shoe", "tube"), ("bottle", "can", "glass"))
CATEGORIES = REAL275.categories
CAMERA, MUG = 3, 6
MATCH_IOU = 0.1  # 3D IoU at which predictions are matched one-to-one to ground truth
ROTATION_LIMIT_DEG = 5.0
TRANSLATION_LIMIT_CM = 2.0


def box_corners(extents: np.ndarray) -> np.ndarray:
    """Corners of an axis-aligned box centred at the origin, shape (3, 8)."""
    half = np.asarray(extents, dtype=float) / 2
    signs = np.array([[1, 1, 1], [1, 1, -1], [-1, 1, 1], [-1, 1, -1], [1, -1, 1], [1, -1, -1], [-1, -1, 1], [-1, -1, -1]])
    return (signs * half).T


def transform_points(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Apply a 4x4 pose to points of shape (3, N)."""
    homogeneous = np.vstack([points, np.ones((1, points.shape[1]), dtype=np.float32)])
    moved = pose @ homogeneous
    return moved[:3, :] / moved[3, :]


def _axis_aligned_iou(pose_a: np.ndarray, pose_b: np.ndarray, extents_a: np.ndarray, extents_b: np.ndarray) -> float:
    """IoU of the axis-aligned bounding boxes of two posed boxes."""
    box_a = transform_points(box_corners(extents_a), pose_a)
    box_b = transform_points(box_corners(extents_b), pose_b)
    max_a, min_a = np.amax(box_a, axis=1), np.amin(box_a, axis=1)
    max_b, min_b = np.amax(box_b, axis=1), np.amin(box_b, axis=1)
    overlap_min, overlap_max = np.maximum(min_a, min_b), np.minimum(max_a, max_b)
    intersection = 0 if np.amin(overlap_max - overlap_min) < 0 else np.prod(overlap_max - overlap_min)
    union = np.prod(max_a - min_a) + np.prod(max_b - min_b) - intersection
    return intersection / union


def iou_3d(pose_a: np.ndarray, pose_b: np.ndarray, extents_a: np.ndarray, extents_b: np.ndarray, handle_visibility: int, name_a: str, name_b: str,
           dataset: Dataset = REAL275) -> float:
    """3D IoU between two posed boxes. For objects of the same symmetric category (see Dataset) the best IoU over 20 rotations of the
    first box about its y axis is returned."""
    symmetric = name_a == name_b and dataset.symmetric(name_a, handle_visibility)
    if not symmetric:
        return _axis_aligned_iou(pose_a, pose_b, extents_a, extents_b)
    best = 0
    for i in range(20):
        theta = 2 * math.pi * i / 20.0
        about_y = np.array([[np.cos(theta), 0, np.sin(theta), 0], [0, 1, 0, 0], [-np.sin(theta), 0, np.cos(theta), 0], [0, 0, 0, 1]])
        best = max(best, _axis_aligned_iou(pose_a @ about_y, pose_b, extents_a, extents_b))
    return best


def match_3d(gt_class_ids, gt_poses, gt_extents, gt_handle_visibility, pred_class_ids, pred_scores, pred_poses, pred_extents,
             iou_threshold: float, dataset: Dataset = REAL275) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one matching of predictions to ground-truth objects at 3D IoU `iou_threshold`.

    Predictions are visited in order of decreasing score; each takes the unmatched ground-truth object of its own class with the highest IoU,
    if that IoU is above the threshold (IoU values are held in single precision). Returns, for each ground-truth object, the index of its matched prediction in the score-sorted
    order (-1 if none), and the sort order of the predictions (indices into the input), so that input index = order[matched index]."""
    n_pred, n_gt = len(pred_class_ids), len(gt_class_ids)
    order = np.argsort(pred_scores)[::-1] if n_pred else np.zeros(0, dtype=int)
    pred_class_ids, pred_poses, pred_extents = (np.asarray(x)[order] for x in (pred_class_ids, pred_poses, pred_extents))
    overlaps = np.zeros((n_pred, n_gt), dtype=np.float32)
    for i in range(n_pred):
        for j in range(n_gt):
            overlaps[i, j] = iou_3d(pred_poses[i], gt_poses[j], pred_extents[i, :], gt_extents[j], gt_handle_visibility[j],
                                    dataset.categories[pred_class_ids[i]], dataset.categories[gt_class_ids[j]], dataset)
    gt_match = -np.ones(n_gt)
    for i in range(n_pred):
        for j in np.argsort(overlaps[i])[::-1]:
            if gt_match[j] > -1:
                continue
            iou = overlaps[i, j]
            if iou < iou_threshold:
                break
            if pred_class_ids[i] != gt_class_ids[j]:
                continue
            if iou > iou_threshold:
                gt_match[j] = i
                break
    return gt_match, order


def pose_error(pose_a: np.ndarray, pose_b: np.ndarray, category: int, handle_visibility: int, dataset: Dataset = REAL275) -> tuple[float, float]:
    """Rotation error (degrees) and translation error (centimetres) between two poses.

    For symmetric categories (see Dataset) only the angle between the object y axes is scored."""
    if not (np.isfinite(pose_a).all() and np.isfinite(pose_b).all()):
        raise ValueError("a pose has non-finite entries")
    rot_a, rot_b = pose_a[:3, :3] / np.cbrt(np.linalg.det(pose_a[:3, :3])), pose_b[:3, :3] / np.cbrt(np.linalg.det(pose_b[:3, :3]))
    if dataset.symmetric(dataset.categories[category], handle_visibility):
        y = np.array([0, 1, 0])
        y_a, y_b = rot_a @ y, rot_b @ y
        theta = np.arccos(np.clip(y_a.dot(y_b) / (np.linalg.norm(y_a) * np.linalg.norm(y_b)), -1.0, 1.0))
    else:
        theta = np.arccos(np.clip((np.trace(rot_a @ rot_b.transpose()) - 1) / 2, -1.0, 1.0))
    return float(theta * 180 / np.pi), float(np.linalg.norm(pose_a[:3, 3] - pose_b[:3, 3]) * 100)


def pose_error_table(gt_class_ids, gt_poses, gt_handle_visibility, pred_poses, dataset: Dataset = REAL275) -> np.ndarray:
    """Rotation and translation errors of every (prediction, ground-truth object) pair, shape (n_pred, n_gt, 2)."""
    table = np.zeros((len(pred_poses), len(gt_class_ids), 2))
    for i in range(len(pred_poses)):
        for j in range(len(gt_class_ids)):
            table[i, j, :] = pose_error(pred_poses[i], gt_poses[j], int(gt_class_ids[j]), gt_handle_visibility[j], dataset)
    return table


def match_pose(errors: np.ndarray, pred_class_ids, gt_class_ids, max_deg: float, max_cm: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matching of predictions to ground truth by pose error: each prediction, in order, takes the unmatched ground-truth object
    of its class with the smallest sum of rotation and translation error, if both are within the limits.
    Returns the matched prediction of each ground-truth object and the matched object of each prediction (-1 if none)."""
    n_pred, n_gt = len(pred_class_ids), len(gt_class_ids)
    gt_match, pred_match = -np.ones(n_gt), -np.ones(n_pred)
    for i in range(n_pred):
        for j in np.argsort(errors[i, :, :].sum(axis=-1)):
            if gt_match[j] > -1 or pred_class_ids[i] != gt_class_ids[j]:
                continue
            if errors[i, j, 0] > max_deg or errors[i, j, 1] > max_cm:
                continue
            gt_match[j], pred_match[i] = i, j
            break
    return gt_match, pred_match


def average_precision(pred_match: np.ndarray, pred_scores: np.ndarray, gt_match: np.ndarray) -> float:
    """Area under the precision-recall curve (interpolated precision) from pose matches, as a fraction."""
    by_score = np.argsort(pred_scores)[::-1]
    pred_match = pred_match[by_score]
    precisions = np.cumsum(pred_match > -1) / (np.arange(len(pred_match)) + 1)
    recalls = np.cumsum(pred_match > -1).astype(np.float32) / len(gt_match)
    precisions = np.concatenate([[0], precisions, [0]])
    recalls = np.concatenate([[0], recalls, [1]])
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = np.maximum(precisions[i], precisions[i + 1])
    steps = np.where(recalls[:-1] != recalls[1:])[0] + 1
    return float(np.sum((recalls[steps] - recalls[steps - 1]) * precisions[steps]))


@dataclass
class CategoryMatches:
    """The 3D matches of one category in one frame: indices into the frame's ground truth and predictions of the matched pairs."""

    gt_index: np.ndarray  # matched ground-truth objects, in ground-truth order
    pred_index: np.ndarray  # matched predictions, in order of decreasing score


def match_category(result: dict, category: int, match_iou: float = MATCH_IOU, dataset: Dataset = REAL275) -> CategoryMatches | None:
    """3D matching of one category in one frame at IoU `match_iou`; None if the frame has no matched object of the category."""
    gt_classes = np.asarray(result["gt_class_ids"]).astype(np.int32)
    pred_classes = np.asarray(result["pred_class_ids"])
    if len(gt_classes) == 0 or len(pred_classes) == 0:
        return None
    g, p = np.where(gt_classes == category)[0], np.where(pred_classes == category)[0]
    if len(g) == 0 or len(p) == 0:
        return None
    handle = np.asarray(result["gt_handle_visibility"])[g] if dataset.mug_handle_rule else np.ones(len(g))
    gt_match, order = match_3d(gt_classes[g], np.array(result["gt_RTs"])[g], np.array(result["gt_scales"])[g], handle, pred_classes[p],
                               np.asarray(result["pred_scores"])[p], np.array(result["pred_RTs"])[p], np.asarray(result["pred_scales"])[p], match_iou, dataset)
    matched = gt_match > -1
    if not matched.any():
        return None
    in_sorted_order = np.zeros(len(order), dtype=bool)
    in_sorted_order[gt_match[matched].astype(int)] = True
    return CategoryMatches(gt_index=g[matched], pred_index=p[order][in_sorted_order])


def pose_stage(result: dict, matches: CategoryMatches, pred_poses: np.ndarray | None = None,
               dataset: Dataset = REAL275) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pose matching at 5 deg 2 cm among the 3D-matched pairs of one category in one frame.

    `pred_poses` (all predictions of the frame) replaces the predicted poses of `result` if given. Returns the matched prediction of each
    matched ground-truth object, the scores of the matched predictions, and the matched object of each matched prediction."""
    poses = np.array(result["pred_RTs"] if pred_poses is None else pred_poses)
    gt_classes = np.asarray(result["gt_class_ids"]).astype(np.int32)[matches.gt_index]
    handle = np.asarray(result["gt_handle_visibility"])[matches.gt_index] if dataset.mug_handle_rule else np.ones(len(matches.gt_index))
    errors = pose_error_table(gt_classes, np.array(result["gt_RTs"])[matches.gt_index], handle, poses[matches.pred_index], dataset)
    gt_match, pred_match = match_pose(errors, np.asarray(result["pred_class_ids"])[matches.pred_index], gt_classes, ROTATION_LIMIT_DEG, TRANSLATION_LIMIT_CM)
    return gt_match, np.asarray(result["pred_scores"])[matches.pred_index], pred_match


def category_frame_stats(result: dict, category: int, match_iou: float = MATCH_IOU, dataset: Dataset = REAL275) -> tuple | None:
    """Pose-stage result of one category in one frame (see pose_stage), or None if nothing is matched."""
    matches = match_category(result, category, match_iou, dataset)
    return None if matches is None else pose_stage(result, matches, dataset=dataset)


def pooled_ap(parts: list) -> float:
    """AP (percent) of one category from per-frame pose-stage results (None entries are skipped)."""
    parts = [p for p in parts if p is not None]
    gt_match = np.concatenate([p[0] for p in parts])
    scores = np.concatenate([p[1] for p in parts])
    pred_match = np.concatenate([p[2] for p in parts])
    return 100 * average_precision(pred_match, scores, gt_match)


def category_ap(results: list[dict], match_iou: float = MATCH_IOU, dataset: Dataset = REAL275) -> np.ndarray:
    """5 deg 2 cm AP in percent per class index (1 to the last category) with one-to-one 3D matching at IoU `match_iou`; index 0 is unused."""
    ap = np.zeros(len(dataset.categories))
    for c in range(1, len(dataset.categories)):
        ap[c] = pooled_ap([category_frame_stats(r, c, match_iou, dataset) for r in results])
    return ap
