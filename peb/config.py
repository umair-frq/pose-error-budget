"""Paths read from a JSON configuration file; relative paths are resolved against the file's folder."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "paths.json"


@dataclass(frozen=True)
class Config:
    """Locations of the dataset and the saved predictions, and the random seed used by the resampling analyses."""

    seed: int
    nocs_root: Path
    camera25_ground_truth: Path | None  # folder nocs_results/val of deformnet_eval.zip
    frame_map: Path
    predictions: dict[str, Path]

    def prediction(self, name: str) -> Path:
        """Location of the predictions listed under `name`; stops with a message if the configuration has none."""
        if name not in self.predictions:
            raise SystemExit(f"the configuration has no predictions entry '{name}'")
        return self.predictions[name]


def load_config(path: Path) -> Config:
    """Read a configuration file (see configs/paths.example.json)."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = path.resolve().parent

    def resolve(p: str) -> Path:
        return (base / p).resolve()

    def required(key: str) -> Path:
        if key not in raw:
            raise SystemExit(f"the configuration file {path} has no '{key}' entry")
        return resolve(raw[key])

    return Config(
        seed=int(raw.get("seed", 0)),
        nocs_root=required("nocs_root"),
        camera25_ground_truth=resolve(raw["camera25_ground_truth"]) if "camera25_ground_truth" in raw else None,
        frame_map=required("frame_map"),
        predictions={name: resolve(p) for name, p in raw["predictions"].items()},
    )


def make_parser(description: str | None) -> argparse.ArgumentParser:
    """Argument parser with the --config option shared by all scripts."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="JSON file with the paths (default: configs/paths.json)")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "tables", help="folder for the output tables")
    return parser
