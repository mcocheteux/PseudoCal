"""Load KITTI-C2L parquet rows as :class:`RawSample` (no UniCal preprocessor)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from unical.utils.geometry import load_image_rgb
from unical.utils.transform import Transform

from pseudocal.cascade.local_data import MissingLocalDataError, require_kitti_c2l, require_kitti_raw
from pseudocal.cascade.runner import RawSample

CM_TO_M = 1.0 / 100.0


def _drive_dir(kitti_raw_root: Path, raw_date: str, raw_drive: str) -> Path:
    return kitti_raw_root / raw_date / f"{raw_date}_drive_{raw_drive}_sync"


def _row_transform(row: dict, prefix: str) -> Transform:
    rotation = np.array(row[f"{prefix}_R_cam_from_velo"], dtype=np.float32).reshape(3, 3)
    translation_m = np.array(row[f"{prefix}_t_cam_from_velo_cm"], dtype=np.float32) * CM_TO_M
    return Transform.from_rotation_translation(rotation, translation_m)


def load_c2l_rows(
    parquet_path: str | Path,
    *,
    stages: set[int] | None = None,
    sequences: set[str] | None = None,
    exclude_sequences: set[str] | None = None,
    limit: int | None = None,
) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise MissingLocalDataError(
            "pyarrow",
            "pyarrow",
            "Install the unical-plus extra (pyarrow) to read KITTI-C2L parquet.",
        ) from exc
    path = Path(parquet_path)
    if not path.is_file():
        raise MissingLocalDataError("KITTI-C2L parquet", path)
    rows = pq.read_table(path).to_pylist()
    if stages is not None:
        rows = [r for r in rows if r["stage"] in stages]
    if sequences is not None:
        rows = [r for r in rows if r["sequence"] in sequences]
    if exclude_sequences is not None:
        rows = [r for r in rows if r["sequence"] not in exclude_sequences]
    if limit is not None:
        rows = rows[: int(limit)]
    return rows


def row_to_raw_sample(row: dict, kitti_raw_root: str | Path) -> RawSample:
    root = Path(kitti_raw_root)
    drive_dir = _drive_dir(root, row["raw_date"], row["raw_drive"])
    camera_id = int(row["camera_id"])
    frame = int(row["raw_frame_index"])
    img_path = drive_dir / f"image_0{camera_id}" / "data" / f"{frame:010d}.png"
    lidar_path = drive_dir / "velodyne_points" / "data" / f"{frame:010d}.bin"
    if not img_path.is_file():
        raise MissingLocalDataError("KITTI raw image", img_path)
    if not lidar_path.is_file():
        raise MissingLocalDataError("KITTI raw LiDAR", lidar_path)
    img = load_image_rgb(str(img_path))
    pcl = np.fromfile(str(lidar_path), dtype=np.float32).reshape(-1, 4)
    K = np.array(row["camera_intrinsics"], dtype=np.float32).reshape(3, 3)
    T_gt = _row_transform(row, "gt")
    T_init = _row_transform(row, "miscal")
    return RawSample(
        image_rgb=img,
        pcl=pcl,
        K=K,
        T_gt=T_gt,
        T_init=T_init,
        sample_id=str(row.get("sample_id", f"{row['sequence']}_{frame:010d}")),
        sequence=str(row["sequence"]),
        c2l_stage=int(row["stage"]) if "stage" in row else None,
    )


def load_c2l_raw_samples(
    kitti_c2l: str | Path,
    kitti_raw: str | Path,
    *,
    split: str = "test",
    limit: int | None = 8,
    stages: set[int] | None = None,
    sequences: set[str] | None = None,
    exclude_sequences: set[str] | None = None,
) -> list[RawSample]:
    """Load up to ``limit`` raw frames. Raises :class:`MissingLocalDataError` if absent."""
    parquet = require_kitti_c2l(Path(kitti_c2l), split=split)
    require_kitti_raw(Path(kitti_raw))
    rows = load_c2l_rows(
        parquet,
        stages=stages,
        sequences=sequences,
        exclude_sequences=exclude_sequences,
        limit=limit,
    )
    if not rows:
        raise MissingLocalDataError(
            f"KITTI-C2L {split} rows",
            parquet,
            "Filters removed every row; relax --limit / --c2l-stages / sequence filters.",
        )
    return [row_to_raw_sample(r, kitti_raw) for r in rows]
