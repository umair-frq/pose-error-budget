"""Loading saved predictions, assigning frames to scenes, and reading NOCS instance names."""

import json
import pickle
from pathlib import Path

import cv2
import numpy as np

from .config import Config


class _Unpickler(pickle.Unpickler):
    """Reads pickles written with numpy 2 (module numpy._core) under numpy 1.x (module numpy.core)."""

    def find_class(self, module: str, name: str):
        """Resolve a class, mapping numpy 2 module names to their numpy 1.x location."""
        if module.startswith("numpy._core") and not hasattr(np, "_core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)


def load_pickle(path: Path):
    """Unpickle a file written under either numpy generation."""
    with open(path, "rb") as handle:
        return _Unpickler(handle).load()


REAL275_INTRINSICS = np.array([[591.0125, 0, 322.525], [0, 590.16775, 244.11084], [0, 0, 1]])  # camera matrix of the REAL275 test images
METHODS = ("CleanPose", "AG-Pose", "DPDN", "HS-Pose", "MH6D")
SCENES = tuple(f"scene_{k}" for k in range(1, 7))
RESULT_KEYS = ("gt_class_ids", "gt_RTs", "gt_scales", "gt_handle_visibility", "pred_bboxes", "pred_class_ids", "pred_scores", "pred_RTs", "pred_scales")


def load_predictions(path: Path, cfg: Config | None = None) -> list[dict]:
    """Per-frame result dicts of one method: a single pickle of all frames, a folder with one results_*.pkl per frame, or a predictions-only file.

    A predictions-only file (as in the release asset) is a pickled dict with `frames` (result file names such as results_test_scene_1_0000.pkl) and
    `predictions` (one dict per frame with pred_class_ids, pred_scores, pred_RTs and pred_scales). The ground truth of each frame is then read from the
    segmentation results of the NOCS data (nocs_root/segmentation_results/test_trainedwithMask), which needs `cfg`."""
    path = Path(path)
    if path.is_file():
        raw = load_pickle(path)
        if isinstance(raw, dict):
            if cfg is None:
                raise SystemExit(f"{path} holds predictions only; the configuration is needed to read the ground truth")
            truth = Path(cfg.nocs_root) / "segmentation_results" / "test_trainedwithMask"
            ground_truth = (load_pickle(truth / name) for name in raw["frames"])
            raw = [{**{k: gt[k] for k in GT_KEYS}, **prediction} for gt, prediction in zip(ground_truth, raw["predictions"], strict=True)]
    else:
        raw = [load_pickle(p) for p in sorted(path.glob("results_*.pkl"))]
    return [{k: r[k] for k in RESULT_KEYS if k in r} for r in raw]


def load_housecat6d_predictions(folder: Path) -> list[dict]:
    """Per-frame results on HouseCat6D: one pickle per frame in folder/test_scene1 ... test_scene5. Handle visibility is not used there."""
    out = []
    for scene in range(1, 6):
        for path in sorted(Path(folder).glob(f"test_scene{scene}/*.pkl")):
            raw = load_pickle(path)
            result = {k: raw[k] for k in RESULT_KEYS if k in raw}
            result["gt_handle_visibility"] = np.ones_like(result["gt_class_ids"])
            out.append(result)
    return out


GT_KEYS = ("gt_class_ids", "gt_RTs", "gt_scales", "gt_handle_visibility")


def load_camera25_predictions(cfg: Config, path: Path) -> list[dict]:
    """Per-frame results on the CAMERA25 validation frames.

    `path` is either a folder or pickle of complete results (as load_predictions), or a predictions-only pickle: a dict with `frames` (result file
    names such as results_val_00000_0000.pkl) and `predictions` (one dict per frame with pred_class_ids, pred_scores, pred_bboxes, pred_RTs and
    pred_scales). In the second case the ground truth of each frame is read from the folder camera25_ground_truth of the configuration
    (nocs_results/val of deformnet_eval.zip; handle visibility is stored there, not in the NOCS gts.zip)."""
    path = Path(path)
    if path.is_dir():
        return load_predictions(path)
    raw = load_pickle(path)
    if not isinstance(raw, dict):
        return load_predictions(path)
    if cfg.camera25_ground_truth is None:
        raise SystemExit("the configuration has no camera25_ground_truth folder")
    truth = cfg.camera25_ground_truth
    results = []
    for name, prediction in zip(raw["frames"], raw["predictions"], strict=True):
        gt = load_pickle(truth / name)
        results.append({**{k: gt[k] for k in GT_KEYS}, **prediction})
    return results


def frame_key(result: dict) -> tuple:
    """Identifier of a frame: the sorted ground-truth translations."""
    return tuple(sorted(tuple(np.round(rt[:3, 3], 3)) for rt in result["gt_RTs"]))


def frame_names(cfg: Config, method: str, results: list[dict], reference: list[dict]) -> list[str]:
    """Frame name (scene_k_NNNN) of every frame of a method's results.

    CleanPose files are named by frame. For the other methods the frame is found through its ground truth, using the
    AG-Pose results (`reference`, in file order) and the frame map that gives the true frame name of each AG-Pose file."""
    if method == "CleanPose":
        files = sorted(Path(cfg.prediction(method)).glob("results_*.pkl"))
        if len(files) != len(results):
            raise SystemExit(f"{len(files)} CleanPose result files for {len(results)} results")
        return [f.name[len("results_test_"):-4] for f in files]
    frame_map = json.load(open(cfg.frame_map))
    keys = [frame_key(r) for r in reference]
    if len(frame_map) != len(reference) or len(set(keys)) != len(keys):
        raise SystemExit(f"the AG-Pose results ({len(reference)} frames, {len(set(keys))} distinct keys) do not match the frame map ({len(frame_map)} frames)")
    frame_of = dict(zip(keys, (frame_map[n] for n in sorted(frame_map))))
    if len(results) != len(reference) or any(frame_key(r) not in frame_of for r in results):
        raise SystemExit(f"the {method} results do not cover the same {len(reference)} frames as the AG-Pose results")
    return [frame_of[frame_key(r)] for r in results]


def scene_frame_numbers(cfg: Config, scene: int) -> list[int]:
    """Frame numbers of a REAL275 test scene, sorted."""
    folder = Path(cfg.nocs_root) / "real_test" / f"scene_{scene}"
    return sorted(int(p.name[:4]) for p in folder.glob("*_mask.png"))


def frame_objects(folder: Path, number: str) -> tuple[np.ndarray, dict[int, str]]:
    """Instance mask and object models of a REAL275 test frame: the mask holds the instance ids; the models map each instance id (first column of the
    meta file) to the object model name (third column). A three-channel mask is read through its last channel, as in the NOCS code."""
    mask = cv2.imread(str(folder / f"{number}_mask.png"), -1)
    if mask.ndim == 3:
        mask = mask[:, :, 2]
    models = {}
    for line in open(folder / f"{number}_meta.txt"):
        row = line.split()
        if row:
            models[int(row[0])] = row[2]
    return mask, models


def anchor_frames(cfg: Config, scene: int) -> set[int]:
    """For each object model of a scene, the first frame in which it appears; the exact-model predictions skip these frames."""
    folder = Path(cfg.nocs_root) / "real_test" / f"scene_{scene}"
    first: dict[str, int] = {}
    for number in scene_frame_numbers(cfg, scene):
        mask, models = frame_objects(folder, f"{number:04d}")
        for i in np.unique(mask).tolist():
            if i in models and models[i] not in first:
                first[models[i]] = number
    return set(first.values())


def load_exact_model_predictions(cfg: Config, folder: Path) -> list[dict]:
    """Results of an exact-model pose method on the REAL275 test frames that are not anchor frames.

    The ground truth and the object detections (class, score) come from the segmentation results of the NOCS data
    (nocs_root/segmentation_results/test_trainedwithMask). The method's poses are read from folder/scene_k/NNNN.json: a list with one entry
    per detection that was given a pose, holding `det` (detection index), `pose` (4x4), `center` (box centre offset, metres) and `ext`
    (extents, metres). Frames without a file have no predictions."""
    gt_keys = ("gt_class_ids", "gt_RTs", "gt_scales", "gt_handle_visibility")
    results = []
    for scene in range(1, 7):
        skip = anchor_frames(cfg, scene)
        for number in scene_frame_numbers(cfg, scene):
            if number in skip:
                continue
            detection = load_pickle(Path(cfg.nocs_root) / "segmentation_results" / "test_trainedwithMask" / f"results_test_scene_{scene}_{number:04d}.pkl")
            path = Path(folder) / f"scene_{scene}" / f"{number:04d}.json"
            if not path.exists():
                raise SystemExit(f"missing prediction file {path}")
            rows = json.load(open(path))
            if rows and "error" in rows[0]:
                raise SystemExit(f"the run failed on {path}: {rows[0]['error']}")
            poses, extents, classes, scores, gt_index = [], [], [], [], []
            for x in rows:
                shift = np.eye(4)
                shift[:3, 3] = x["center"]
                poses.append((np.array(x["pose"]) @ shift).astype(np.float32))
                extents.append(x["ext"])
                classes.append(detection["pred_class_ids"][x["det"]])
                scores.append(detection["pred_scores"][x["det"]])
                gt_index.append(x["gt"])
            result = {k: detection[k] for k in gt_keys}
            result.update(pred_class_ids=np.array(classes, dtype=np.int64), pred_scores=np.array(scores), pred_RTs=np.array(poses).reshape(-1, 4, 4),
                          pred_scales=np.array(extents, dtype=np.float32).reshape(-1, 3), pred_gt_index=np.array(gt_index, dtype=int))
            results.append(result)
    return results


def instance_ids(mask: np.ndarray, models: dict[int, str], n_gt: int, frame: str) -> list[int]:
    """Instance ids of the ground-truth objects of a REAL275 test frame, in ground-truth order.

    These are the ids of the meta file that appear in the mask (255 is background); their number must equal the number of ground-truth objects."""
    ids = [i for i in np.unique(mask).tolist() if i in models]
    if len(ids) != n_gt:
        raise SystemExit(f"{frame}: the mask holds {len(ids)} objects but the ground truth has {n_gt}")
    return ids


def instance_names(cfg: Config, frame: str, n_gt: int) -> list[str]:
    """Object-model name of every ground-truth object of a REAL275 test frame, in ground-truth order."""
    scene, number = frame[:7], frame[8:]
    mask, models = frame_objects(Path(cfg.nocs_root) / "real_test" / scene, number)
    return [models[i] for i in instance_ids(mask, models, n_gt, frame)]


def iter_methods(cfg: Config, methods=METHODS):
    """Yield (name, results) for each method. AG-Pose results are loaded once."""
    reference = load_predictions(cfg.prediction("AG-Pose"))
    for name in methods:
        yield name, reference if name == "AG-Pose" else load_predictions(cfg.prediction(name), cfg)


def iter_methods_with_scenes(cfg: Config, methods=METHODS):
    """Yield (name, results, scenes) for each method; scenes[i] is the test scene (scene_k) of frame i. AG-Pose results are the frame reference."""
    reference = load_predictions(cfg.prediction("AG-Pose"))  # defines the frame order
    for name in methods:
        results = reference if name == "AG-Pose" else load_predictions(cfg.prediction(name), cfg)
        yield name, results, [f[:7] for f in frame_names(cfg, name, results, reference)]
