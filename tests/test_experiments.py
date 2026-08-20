"""Experiment entrypoints skip cleanly without KITTI-C2L / checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("unical")

from pseudocal.cascade.experiments import (  # noqa: E402
    ExperimentPaths,
    run_experiment,
    write_results,
)
from pseudocal.cascade.local_data import (  # noqa: E402
    MissingLocalDataError,
    require_depth_checkpoint,
    require_kitti_c2l,
)


def test_require_kitti_c2l_errors_with_expected_layout(tmp_path: Path) -> None:
    with pytest.raises(MissingLocalDataError, match="KITTI-C2L") as exc:
        require_kitti_c2l(tmp_path / "missing")
    assert "PSEUDOCAL_KITTI_C2L" in str(exc.value)
    assert "train.parquet" in str(exc.value) or "test.parquet" in str(exc.value)


def test_require_depth_checkpoint_errors_without_snapshot(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PSEUDOCAL_DEPTH_CKPT", str(tmp_path / "also-missing"))
    monkeypatch.setattr("pseudocal.cascade.local_data.huggingface_depth_snapshot", lambda: None)
    with pytest.raises(MissingLocalDataError, match="Depth Anything") as exc:
        require_depth_checkpoint(tmp_path / "no-such-depth")
    assert "Dummy depth is not the paper path" in str(exc.value)
    assert "never download" in str(exc.value)


def test_require_depth_checkpoint_accepts_local_snapshot(tmp_path: Path) -> None:
    snap = tmp_path / "depth_anything"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    assert require_depth_checkpoint(snap) == snap


def test_run_experiment_skips_without_dataset(tmp_path: Path) -> None:
    paths = ExperimentPaths(
        kitti_raw=tmp_path / "kitti_raw",
        kitti_c2l=tmp_path / "kitti_c2l",
        ckpt_dir=tmp_path / "ckpts",
        cache_dir=tmp_path / "cache",
    )
    with pytest.raises(MissingLocalDataError, match="KITTI-C2L"):
        run_experiment("E0", paths=paths, limit=2, out=tmp_path / "e0")


def test_write_results_json_csv(tmp_path: Path) -> None:
    payload = {
        "experiment": "E2",
        "rows": [
            {
                "sample_id": "a",
                "e2_init": "full",
                "rot_mae_deg": 1.2,
                "trans_mae_cm": 3.4,
                "nid_vs_gt": 0.1,
                "mean_point_to_edge_px": 2.0,
                "fusion_safe": True,
            }
        ],
        "gate": {"test_pass_rate": 1.0},
    }
    json_path, csv_path = write_results(tmp_path / "E2", payload)
    text = json_path.read_text()
    assert "nid_vs_gt" in text and "fusion_safe" in text
    csv = csv_path.read_text()
    assert "nid_vs_gt" in csv and "mean_point_to_edge_px" in csv
