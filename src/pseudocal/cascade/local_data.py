"""
Local-path checks for KITTI-C2L / checkpoints / cache.

Experiment scripts never download datasets or backbones. Missing inputs raise
:class:`MissingLocalDataError` with the expected layout.
"""

from __future__ import annotations

import os
from pathlib import Path

EXPECTED_PATHS = """
Expected local layout (nothing is downloaded by these scripts):

  KITTI raw:     $PSEUDOCAL_KITTI_RAW    (default: data/kitti_raw)
                 └── <date>/<date>_drive_<id>_sync/{image_02,velodyne_points}/data/

  KITTI-C2L:     $PSEUDOCAL_KITTI_C2L    (default: data/kitti_c2l)
                 └── {train,test}.parquet
                 Checkout: https://github.com/mcocheteux/KITTI-C2L-Dataset

  Checkpoints:   $PSEUDOCAL_CKPT_DIR     (default: logs/checkpoints)
                 └── {pseudopillars,unical_m,unical_s}/last.ckpt
                 Frozen inference only — this method does not train.

  Depth (paper): $PSEUDOCAL_DEPTH_CKPT   (default: logs/checkpoints/depth_anything)
                 Local HuggingFace snapshot of
                 depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf
                 (directory with config.json + weights). Dummy depth is NOT the
                 paper path and must not be used to fill the E1 cache.
                 A pre-existing HF hub cache snapshot is accepted as fallback;
                 these scripts never download.

  Forward cache: $PSEUDOCAL_CACHE_DIR    (default: logs/cascade_cache)
                 └── forwards/<pipeline>/<sample_id>.npz
                 └── e2/<init>/<sample_id>.npz
                 └── e2/gate_thresholds.json

On a MacBook, build the cache once with checkpoints + on-disk depth present,
then replay E0–E3 from the cache (learned forwards skipped; NID on CPU).
"""

DEPTH_ANYTHING_HUB_ID = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
DEFAULT_DEPTH_CKPT = "logs/checkpoints/depth_anything"


class MissingLocalDataError(FileNotFoundError):
    """KITTI-C2L, KITTI raw, or a checkpoint required for this run is absent."""

    def __init__(self, what: str, path: str | Path, hint: str = "") -> None:
        extra = f" {hint}" if hint else ""
        super().__init__(f"Missing {what}: {path}.{extra}\n{EXPECTED_PATHS}")
        self.what = what
        self.path = Path(path)


def env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


def default_paths() -> dict[str, Path]:
    return {
        "kitti_raw": env_path("PSEUDOCAL_KITTI_RAW", "data/kitti_raw"),
        "kitti_c2l": env_path("PSEUDOCAL_KITTI_C2L", "data/kitti_c2l"),
        "ckpt_dir": env_path("PSEUDOCAL_CKPT_DIR", "logs/checkpoints"),
        "cache_dir": env_path("PSEUDOCAL_CACHE_DIR", "logs/cascade_cache"),
        "depth_ckpt": env_path("PSEUDOCAL_DEPTH_CKPT", DEFAULT_DEPTH_CKPT),
    }


def ckpt_file(ckpt_dir: Path, stage: str) -> Path:
    return Path(ckpt_dir) / stage / "last.ckpt"


def require_dir(what: str, path: Path) -> Path:
    if not path.exists():
        raise MissingLocalDataError(what, path)
    return path


def require_file(what: str, path: Path) -> Path:
    if not path.is_file():
        raise MissingLocalDataError(what, path)
    return path


def require_kitti_c2l(kitti_c2l: Path, split: str = "test") -> Path:
    parquet = Path(kitti_c2l) / f"{split}.parquet"
    if not parquet.is_file():
        raise MissingLocalDataError(
            f"KITTI-C2L {split}.parquet",
            parquet,
            "Clone github.com/mcocheteux/KITTI-C2L-Dataset (or point PSEUDOCAL_KITTI_C2L at it).",
        )
    return parquet


def require_kitti_raw(kitti_raw: Path) -> Path:
    return require_dir("KITTI raw root", Path(kitti_raw))


def _looks_like_hf_snapshot(path: Path) -> bool:
    return path.is_dir() and (path / "config.json").is_file()


def huggingface_depth_snapshot() -> Path | None:
    """Return a local Hub cache snapshot if one already exists (no download)."""
    hub = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / ("models--" + DEPTH_ANYTHING_HUB_ID.replace("/", "--"))
        / "snapshots"
    )
    if not hub.is_dir():
        return None
    for snap in sorted(hub.iterdir(), reverse=True):
        if _looks_like_hf_snapshot(snap):
            return snap
    return None


def require_depth_checkpoint(depth_ckpt: Path | None = None) -> Path:
    """
    Resolve the on-disk Depth-Anything snapshot used by PseudoPillars.

    Dummy depth is not ±180° capture and must not fill the E1 cache. Missing
    weights raise :class:`MissingLocalDataError` — nothing is downloaded.
    """
    candidates: list[Path] = []
    if depth_ckpt is not None:
        candidates.append(Path(depth_ckpt))
    candidates.append(env_path("PSEUDOCAL_DEPTH_CKPT", DEFAULT_DEPTH_CKPT))
    hf = huggingface_depth_snapshot()
    if hf is not None:
        candidates.append(hf)
    seen: set[Path] = set()
    for path in candidates:
        path = path.expanduser()
        if path in seen:
            continue
        seen.add(path)
        if _looks_like_hf_snapshot(path):
            return path
    raise MissingLocalDataError(
        "Depth Anything V2 metric checkpoint",
        env_path("PSEUDOCAL_DEPTH_CKPT", DEFAULT_DEPTH_CKPT),
        "Need a local snapshot of "
        f"{DEPTH_ANYTHING_HUB_ID} (config.json + weights) at "
        f"$PSEUDOCAL_DEPTH_CKPT or {DEFAULT_DEPTH_CKPT}. "
        "Dummy depth is not the paper path and must not be used to fill the E1 cache. "
        "These scripts never download the backbone.",
    )


def require_checkpoints(
    ckpt_dir: Path, stages: tuple[str, ...] = ("pseudopillars", "unical_m", "unical_s")
) -> dict[str, Path]:
    found: dict[str, Path] = {}
    missing: list[str] = []
    for stage in stages:
        path = ckpt_file(ckpt_dir, stage)
        if path.is_file():
            found[stage] = path
        else:
            missing.append(str(path))
    if missing:
        raise MissingLocalDataError(
            "frozen checkpoints",
            ckpt_dir,
            "Need " + ", ".join(missing) + " (or a populated forward cache).",
        )
    return found
