"""Figure 3: REAL275 test crops with ground-truth axes (black, solid) and CleanPose axes (orange, dashed). (a) camera, rotation error above 5 deg and
translation below 2 cm, closest to 8 deg; (b) laptop failing by translation only, translation closest to the median; (c) mug with twist above
5 deg and swing below 3 deg, (d) the reverse, each closest to the median of its group. Writes fig3_qualitative_examples.pdf and .png."""

from pathlib import Path

import cv2
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D

import matplotlib.pyplot as plt

from peb.config import load_config, make_parser
from peb.data import REAL275_INTRINSICS, frame_names, instance_names, load_predictions
from peb.matching import matched_objects
from peb.rotation import unit
from peb.scoring import CAMERA, CATEGORIES, MUG

LAPTOP = CATEGORIES.index("laptop")
GT_COLOR, PRED_COLOR = "#000000", "#d95f02"
FILL = 0.65  # the projected object box fills at least this share of the panel width
LAPTOP_FILL = 0.80  # the same for the laptop panel, which is cropped around the two axis sets


def project(points: np.ndarray) -> np.ndarray:
    """Pixel coordinates of 3D points (camera frame, metres), shape (N, 3) -> (N, 2)."""
    uv = (REAL275_INTRINSICS @ points.T).T
    return uv[:, :2] / uv[:, 2:3]


def draw_axes(ax, rotation, translation, length, color, style, zorder) -> None:
    """Draw the x and y axes of a pose as arrows of the given length."""
    origin = project(translation[None])[0]
    for i in (0, 1):  # x axis (handle direction for mugs) and y axis (up)
        direction = np.zeros(3)
        direction[i] = length
        end = project((rotation @ direction + translation)[None])[0]
        ax.annotate("", xy=end, xytext=origin, zorder=zorder,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, linestyle=style, mutation_scale=8, shrinkA=0, shrinkB=0,
                                    path_effects=[pe.withStroke(linewidth=3.0, foreground="white", alpha=0.9)]))


def main() -> None:
    plt.switch_backend("Agg")
    parser = make_parser(__doc__)
    parser.add_argument("--figures-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    args = parser.parse_args()
    cfg = load_config(args.config)
    results = load_predictions(cfg.prediction("CleanPose"))
    frames = frame_names(cfg, "CleanPose", results, results)
    real = Path(cfg.nocs_root) / "real_test"
    records = []
    for m in matched_objects(results):
        if m.category not in (CAMERA, LAPTOP, MUG):
            continue
        twist, swing = m.twist_swing_deg
        scene, number = int(frames[m.frame][6:7]), int(frames[m.frame][8:])
        model = instance_names(cfg, frames[m.frame], len(results[m.frame]["gt_class_ids"]))[m.gt]
        records.append(dict(m=m, twist=twist, swing=swing, scene=scene, number=number, model=model))
    cameras = [x for x in records if x["m"].category == CAMERA and x["m"].rotation_error > 5 and x["m"].translation_error < 2]
    a = min(cameras, key=lambda x: abs(x["m"].rotation_error - 8))
    laptops = [x for x in records if x["m"].category == LAPTOP and x["m"].rotation_error < 5 and x["m"].translation_error >= 2]
    median_translation = float(np.median([x["m"].translation_error for x in laptops]))
    b = min(laptops, key=lambda x: (abs(x["m"].translation_error - median_translation), x["scene"], x["number"]))
    mugs = [x for x in records if x["m"].category == MUG]
    twist_group = [x for x in mugs if x["twist"] > 5 and x["swing"] < 3]
    swing_group = [x for x in mugs if x["swing"] > 5 and x["twist"] < 3]
    c = min(twist_group, key=lambda x: abs(x["twist"] - np.median([y["twist"] for y in twist_group])))
    median_swing = np.median([y["swing"] for y in swing_group])
    d = min([x for x in swing_group if x["model"] != c["model"]] or swing_group, key=lambda x: abs(x["swing"] - median_swing))

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "STIX Two Text", "STIXGeneral"], "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    # square panels placed explicitly (inches) with the same gap horizontally and vertically
    fig_width, margin, gap, legend_height = 3.5, 0.03, 0.05, 0.26
    panel = (fig_width - 2 * margin - gap) / 2
    fig_height = margin + 2 * panel + gap + legend_height
    fig = plt.figure(figsize=(fig_width, fig_height))
    axes = []
    for row in range(2):
        for col in range(2):
            left = margin + col * (panel + gap)
            bottom = fig_height - margin - (row + 1) * panel - row * gap
            axes.append(fig.add_axes((left / fig_width, bottom / fig_height, panel / fig_width, panel / fig_height)))
    for ax, x, tag in zip(axes, (a, b, c, d), "abcd"):
        m = x["m"]
        image = cv2.cvtColor(cv2.imread(str(real / f"scene_{x['scene']}" / f"{x['number']:04d}_color.png")), cv2.COLOR_BGR2RGB)
        r = results[m.frame]
        extent = np.asarray(r["gt_scales"][m.gt], float) * unit(r["gt_RTs"][m.gt])[1]  # NOCS-normalised extents times the pose scale, in metres
        length = 0.5 * float(np.max(extent))
        corners = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)]) * extent
        points = project((m.gt_rotation @ corners.T).T + m.gt_translation)
        low, high = points.min(0), points.max(0)
        if m.category == LAPTOP:  # crop tight around the two axis sets so that the offset between the solid and the dashed axes is visible
            ends = []
            for rotation, translation in ((m.gt_rotation, m.gt_translation), (m.pred_rotation, m.pred_translation)):
                ends += [project(translation[None])[0]] + [project((rotation @ (np.eye(3)[i] * length) + translation)[None])[0] for i in (0, 1)]
            low, high = np.array(ends).min(0), np.array(ends).max(0)
        middle = (low + high) / 2
        height, width = image.shape[:2]
        half = min(max(max(high - low) / (LAPTOP_FILL if m.category == LAPTOP else FILL) / 2, 28.0 if m.category == LAPTOP else 60.0), height / 2, width / 2)
        middle = np.array([np.clip(middle[0], half, width - half), np.clip(middle[1], half, height - half)])
        ax.imshow(image, interpolation="lanczos")
        draw_axes(ax, m.gt_rotation, m.gt_translation, length, GT_COLOR, "-", 5)
        draw_axes(ax, m.pred_rotation, m.pred_translation, length, PRED_COLOR, (0, (2.5, 1.6)), 6)
        ax.set_xlim(middle[0] - half, middle[0] + half)
        ax.set_ylim(middle[1] + half, middle[1] - half)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
        if m.category == CAMERA:
            label = f"({tag}) rotation {m.rotation_error:.1f}°\ntranslation {m.translation_error:.1f} cm"
        elif m.category == LAPTOP:
            label = f"({tag}) translation {m.translation_error:.1f} cm\nrotation {m.rotation_error:.1f}°"
        else:
            label = f"({tag}) twist {x['twist']:.1f}°\nswing {x['swing']:.1f}°"
        label_x, label_align = (0.97, "right") if m.category == LAPTOP else (0.03, "left")  # the label of the laptop panel sits top right so that the ground-truth arrowhead stays visible
        ax.text(label_x, 0.97, label, transform=ax.transAxes, fontsize=8, va="top", ha=label_align, color="black", bbox=dict(facecolor="white", alpha=0.9, pad=1.6, lw=0), zorder=10)
        print(f"({tag}) scene_{x['scene']} frame {x['number']:04d} model {x['model']}: rotation {m.rotation_error:.2f} deg, translation {m.translation_error:.2f} cm, "
              f"twist {x['twist']:.2f}, swing {x['swing']:.2f}")
    fig.legend(handles=[Line2D([0], [0], color=GT_COLOR, lw=1.8, label="ground truth"), Line2D([0], [0], color=PRED_COLOR, lw=1.8, linestyle=(0, (2.5, 1.6)), label="CleanPose")],
               loc="lower center", ncol=2, fontsize=8, frameon=False, handlelength=2.4, columnspacing=1.6, bbox_to_anchor=(0.5, 0.0))
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(args.figures_dir / f"fig3_qualitative_examples.{suffix}", dpi=300)


if __name__ == "__main__":
    main()
