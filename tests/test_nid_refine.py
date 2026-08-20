"""NID photometric refine — offline synthetic fixtures, no KITTI / weights."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("unical")

from unical.utils.transform import Transform  # noqa: E402

from pseudocal.cascade.nid_refine import (  # noqa: E402
    NIDConfig,
    NIDRefineStage,
    nid_from_pairs,
    refine_extrinsic,
)
from pseudocal.cascade.runner import CascadeCalibrator, RawSample  # noqa: E402


def _transform(tx: float = 0.0, ty: float = 0.0, tz: float = 0.0, yaw: float = 0.0) -> Transform:
    return Transform.from_euler(
        np.array([tx, ty, tz], dtype=np.float32),
        np.array([0.0, 0.0, yaw], dtype=np.float32),
    )


def _synthetic_scene(
    h: int = 48, w: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Transform]:
    """Vertical intensity step that matches LiDAR reflectivity at identity."""
    fx = fy = 40.0
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    us = np.linspace(2.0, w - 3.0, 28)
    vs = np.linspace(2.0, h - 3.0, 20)
    uu, vv = np.meshgrid(us, vs)
    z = 8.0
    x = (uu - cx) / fx * z
    y = (vv - cy) / fy * z
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, w // 2 :] = 255
    intensity = (uu >= w / 2).astype(np.float32)
    pcl = np.stack(
        [x.ravel(), y.ravel(), np.full(x.size, z, dtype=np.float32), intensity.ravel()],
        axis=1,
    ).astype(np.float32)
    T_gt = _transform()
    return img, pcl, K, T_gt


def test_nid_from_pairs_zero_when_identical() -> None:
    x = np.repeat([0.1, 0.9], 50)
    assert nid_from_pairs(x, x) == pytest.approx(0.0, abs=1e-6)


def test_nid_from_pairs_high_when_independent() -> None:
    rng = np.random.default_rng(0)
    x = rng.random(4000)
    y = rng.random(4000)
    assert nid_from_pairs(x, y) > nid_from_pairs(x, x) + 0.3


def test_nid_at_gt_lower_than_small_perturbation() -> None:
    img, pcl, K, T_gt = _synthetic_scene()
    cfg = NIDConfig(maxiter=0, max_points=10_000, seed=0)
    T_bad = _transform(yaw=float(np.deg2rad(3.0)))
    nid_gt = refine_extrinsic(img, pcl, T_gt, K, cfg)[1]
    nid_bad = refine_extrinsic(img, pcl, T_bad, K, cfg)[1]
    assert nid_gt < nid_bad


def test_nid_refine_does_not_explode_in_basin() -> None:
    img, pcl, K, T_gt = _synthetic_scene()
    T_bad = _transform(yaw=float(np.deg2rad(2.0)))
    cfg = NIDConfig(maxiter=40, rot_bound_deg=5.0, trans_bound_m=0.2, seed=0)
    T_out, nid_before, nid_after = refine_extrinsic(img, pcl, T_bad, K, cfg)
    assert np.isfinite(nid_before) and np.isfinite(nid_after)
    assert nid_after <= nid_before + 1e-9
    # Composition sanity: refined pose is a rigid transform.
    np.testing.assert_allclose(T_out.matrix[3], [0, 0, 0, 1], atol=1e-5)
    rel = T_out.inverse() @ T_gt
    assert float(np.abs(rel.euler).sum()) < np.pi


def test_nid_stage_identity_residual_when_maxiter_zero() -> None:
    img, pcl, K, T_gt = _synthetic_scene()
    T_init = _transform(0.01, 0.0, 0.0, 0.02)
    raw = RawSample(image_rgb=img, pcl=pcl, K=K, T_gt=T_gt, T_init=T_init)
    stage = NIDRefineStage(NIDConfig(maxiter=0))
    residual = stage.predict(raw, T_init, torch.device("cpu"))
    T_out = residual.inverse() @ T_init
    np.testing.assert_allclose(T_out.matrix, T_init.matrix, atol=1e-5)


def test_cascade_with_nid_stage_composes_transform() -> None:
    img, pcl, K, T_gt = _synthetic_scene()
    d1 = _transform(0.05, 0.0, 0.0, 0.1)
    T_init = d1 @ T_gt
    raw = RawSample(image_rgb=img, pcl=pcl, K=K, T_gt=T_gt, T_init=T_init)

    class _ConstantStage:
        name = "const"

        def __init__(self, residual: Transform) -> None:
            self._residual = residual

        def predict(self, raw: RawSample, T_current: Transform, device: torch.device) -> Transform:
            return self._residual

    cal = CascadeCalibrator(
        [_ConstantStage(d1), NIDRefineStage(NIDConfig(maxiter=0))],
        device="cpu",
    )
    T_pred = cal.calibrate(raw)
    # Constant stage inverts d1; NID with maxiter=0 is an identity residual.
    np.testing.assert_allclose(T_pred.matrix, T_gt.matrix, atol=1e-4)
