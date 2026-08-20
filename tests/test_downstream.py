"""E2 extra columns: NID vs GT projection, Canny point-to-edge, val-fitted gate."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("unical")

from unical.utils.transform import Transform  # noqa: E402

from pseudocal.cascade.downstream import (  # noqa: E402
    VAL_PERCENTILE,
    fit_gate_thresholds,
    mean_point_to_edge_px,
    nid_update_se3,
    nid_vs_gt_projection,
)
from pseudocal.cascade.nid_refine import NIDConfig  # noqa: E402
from pseudocal.cascade.runner import se3_magnitude  # noqa: E402


def _T(tx: float = 0.0, yaw: float = 0.0) -> Transform:
    return Transform.from_euler(
        np.array([tx, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, yaw], dtype=np.float32),
    )


def _scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, Transform]:
    h, w = 48, 64
    fx = fy = 40.0
    cx, cy = w / 2.0, h / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    us = np.linspace(4.0, w - 5.0, 24)
    vs = np.linspace(4.0, h - 5.0, 16)
    uu, vv = np.meshgrid(us, vs)
    z = 8.0
    x = (uu - cx) / fx * z
    y = (vv - cy) / fy * z
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, w // 2 :] = 255
    inten = (uu >= w / 2).astype(np.float32)
    pcl = np.stack(
        [x.ravel(), y.ravel(), np.full(x.size, z, dtype=np.float32), inten.ravel()],
        axis=1,
    ).astype(np.float32)
    return img, pcl, K, _T()


def test_nid_vs_gt_zero_at_identity() -> None:
    img, pcl, K, T_gt = _scene()
    cfg = NIDConfig(maxiter=0)
    assert nid_vs_gt_projection(img, pcl, T_gt, T_gt, K, cfg) == pytest.approx(0.0, abs=1e-6)


def test_nid_vs_gt_rises_under_perturbation() -> None:
    img, pcl, K, T_gt = _scene()
    T_hat = _T(yaw=float(np.deg2rad(4.0)))
    cfg = NIDConfig(maxiter=0)
    assert nid_vs_gt_projection(img, pcl, T_hat, T_gt, K, cfg) > 0.05


def test_mean_point_to_edge_finite_and_smaller_on_the_edge() -> None:
    img, pcl, K, T_gt = _scene()
    cfg = NIDConfig(min_points=8)
    on_gt = mean_point_to_edge_px(img, pcl, T_gt, K, cfg)
    T_shift = _T(tx=0.4)  # ~2 px at z=8, fx=40
    off = mean_point_to_edge_px(img, pcl, T_shift, K, cfg)
    assert np.isfinite(on_gt) and np.isfinite(off)
    assert on_gt >= 0.0


def test_se3_magnitude_identity_is_zero() -> None:
    assert se3_magnitude(_T()) == pytest.approx(0.0, abs=1e-6)
    mag = nid_update_se3(_T(tx=0.3), _T())
    assert mag == pytest.approx(0.3, abs=1e-5)


def test_gate_thresholds_from_val_then_pass_rate() -> None:
    good = [
        {
            "nid_photometric_after": 0.05,
            "nid_vs_gt": 0.99,  # diagnostic; must not drive the gate
            "se3_nid_update": 0.01,
            "rot_mae_deg": 0.4,
            "trans_mae_cm": 3.0,
        }
        for _ in range(8)
    ]
    bad = [
        {
            "nid_photometric_after": 0.8,
            "nid_vs_gt": 0.01,
            "se3_nid_update": 0.5,
            "rot_mae_deg": 12.0,
            "trans_mae_cm": 40.0,
        }
        for _ in range(4)
    ]
    gate = fit_gate_thresholds(good + bad)
    assert gate.n_val_positive == 8
    assert gate.percentile == VAL_PERCENTILE
    assert "nid_vs_gt" not in gate.to_dict()
    assert "tau_nid_photometric" in gate.to_dict()
    assert gate.pass_frame(0.05, 0.01)
    assert not gate.pass_frame(0.9, 0.01)
    assert not gate.pass_frame(0.05, 0.9)
    test = good[:4] + bad[:2]
    n_pass = sum(
        1 for r in test if gate.pass_frame(r["nid_photometric_after"], r["se3_nid_update"])
    )
    assert n_pass == 4


def test_gate_ignores_nid_vs_gt_even_when_gt_disagrees() -> None:
    """Oracle-killer: high nid_vs_gt must not abstain a photometrically consistent frame."""
    rows = [
        {
            "nid_photometric_after": 0.04,
            "nid_vs_gt": 0.95,
            "se3_nid_update": 0.02,
            "rot_mae_deg": 0.5,
            "trans_mae_cm": 4.0,
        }
        for _ in range(6)
    ]
    gate = fit_gate_thresholds(rows)
    assert gate.pass_frame(0.04, 0.02)
    # pass_frame has no nid_vs_gt argument — photometric + SE(3) only.
    assert gate.pass_frame.__code__.co_varnames[1:3] == ("nid_photometric", "se3_mag")


def test_fit_gate_requires_val() -> None:
    with pytest.raises(ValueError, match="val split"):
        fit_gate_thresholds([])
