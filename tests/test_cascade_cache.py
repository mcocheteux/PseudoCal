"""Forward-cache round-trip and E2 extra-column cache (no KITTI)."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("unical")

from unical.utils.transform import Transform  # noqa: E402

from pseudocal.cascade.cache import ForwardCache  # noqa: E402


def _T(tx: float, yaw: float = 0.0) -> Transform:
    return Transform.from_euler(
        np.array([tx, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, yaw], dtype=np.float32),
    )


def test_forward_cache_round_trip(tmp_path) -> None:
    cache = ForwardCache(tmp_path)
    T_init = _T(0.1, 0.2)
    T_gt = _T(0.0, 0.0)
    T_pp = _T(0.05, 0.05)
    K = np.eye(3, dtype=np.float32)
    cache.save_forward(
        "full",
        "seq09_frame0001",
        T_init=T_init,
        T_gt=T_gt,
        K=K,
        T_after={"PseudoPillars": T_pp},
        elapsed_ms={"PseudoPillars": 12.5},
    )
    hit = cache.load_forward("full", "seq09_frame0001")
    np.testing.assert_allclose(hit["T_init"].matrix, T_init.matrix, atol=1e-6)
    np.testing.assert_allclose(hit["T_gt"].matrix, T_gt.matrix, atol=1e-6)
    np.testing.assert_allclose(hit["T_after"]["PseudoPillars"].matrix, T_pp.matrix, atol=1e-6)
    assert hit["elapsed_ms"]["PseudoPillars"] == pytest.approx(12.5)
    np.testing.assert_allclose(hit["K"], K)


def test_e2_cache_round_trip(tmp_path) -> None:
    cache = ForwardCache(tmp_path)
    T_c = _T(0.02)
    T_n = _T(0.01)
    cols = {
        "nid_vs_gt": 0.12,
        "mean_point_to_edge_px": 3.4,
        "se3_nid_update": 0.05,
        "rot_mae_deg": 1.1,
        "trans_mae_cm": 4.2,
    }
    cache.save_e2("full", "abc", T_cascade=T_c, T_nid=T_n, columns=cols)
    hit = cache.load_e2("full", "abc")
    np.testing.assert_allclose(hit["T_cascade"].matrix, T_c.matrix, atol=1e-6)
    np.testing.assert_allclose(hit["T_nid"].matrix, T_n.matrix, atol=1e-6)
    assert hit["columns"]["nid_vs_gt"] == pytest.approx(0.12)
    assert hit["columns"]["mean_point_to_edge_px"] == pytest.approx(3.4)
    gate = {"tau_nid_photometric": 0.2, "tau_se3": 0.1, "rule": "test"}
    cache.save_gate(gate)
    assert cache.load_gate()["tau_nid_photometric"] == pytest.approx(0.2)
