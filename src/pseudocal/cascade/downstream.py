"""
E2 extra columns — no new detector.

After NID, project the cloud with ``T_hat`` and report:

1. **``nid_vs_gt`` (diagnostic only).** Same histogram NID as the refine,
   comparing grayscale samples of *the same LiDAR points* at the predicted
   projection vs the GT projection. 0 when ``T_hat = T_gt``. **Never a gate
   input** — it needs ground truth.
2. **Mean point-to-edge distance (px).** Project with ``T_hat``, then the L2
   distance-transform to PseudoCal's existing Canny
   (:func:`~pseudocal.pseudolidar.canny_edge_mask` at the same 50/150
   thresholds, ``dilate=0`` so the distance is to the edge itself).
3. **Fusion-safe gate (no GT at test time).** Abstain if photometric
   ``NID(image, LiDAR | T_hat)`` **or** the SE(3) magnitude of
   ``T_NID · T_cascade⁻¹`` exceeds a threshold. Thresholds are the 95th
   percentiles on a val split among frames whose post-NID pose is already
   accurate (rot MAE < 2°, trans MAE < 20 cm); see :func:`fit_gate_thresholds`.

These numbers are cached next to E2 so a MacBook replay does not re-project
the learned cascade.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
from unical.utils.transform import Transform

from pseudocal.cascade.nid_refine import (
    NIDConfig,
    image_feature_map,
    nid_cost,
    nid_from_pairs,
    project_lidar_indexed,
    sample_image_at,
)
from pseudocal.cascade.runner import pose_errors, se3_magnitude
from pseudocal.pseudolidar import canny_edge_mask

# Val rule: a frame is a positive (should-pass) example when the post-NID pose
# is already inside the photometric basin that NID is meant to polish.
VAL_ROT_MAX_DEG = 2.0
VAL_TRANS_MAX_CM = 20.0
VAL_PERCENTILE = 95.0
MIN_VAL_POSITIVES = 3


def nid_vs_gt_projection(
    image_rgb: np.ndarray,
    pcl: np.ndarray,
    T_hat: Transform,
    T_gt: Transform,
    K: np.ndarray,
    cfg: NIDConfig | None = None,
) -> float:
    """
    Histogram NID between image grayscale at the predicted vs GT projections.

    Same estimator as the refine. Points that are out of frame under either
    pose are dropped so the two 1-D arrays stay in correspondence.
    """
    cfg = cfg or NIDConfig()
    feat = image_feature_map(image_rgb, cfg.image_feature)
    hw = feat.shape[:2]
    u_h, v_h, _, _, keep_h = project_lidar_indexed(
        pcl, T_hat.matrix, K, cfg.min_depth, cfg.max_depth, hw
    )
    u_g, v_g, _, _, keep_g = project_lidar_indexed(
        pcl, T_gt.matrix, K, cfg.min_depth, cfg.max_depth, hw
    )
    keep = keep_h & keep_g
    if int(keep.sum()) < cfg.min_points:
        return 1.0
    x = sample_image_at(feat, u_h[keep], v_h[keep])
    y = sample_image_at(feat, u_g[keep], v_g[keep])
    return nid_from_pairs(x, y, n_bins=cfg.n_bins)


def mean_point_to_edge_px(
    image_rgb: np.ndarray,
    pcl: np.ndarray,
    T_hat: Transform,
    K: np.ndarray,
    cfg: NIDConfig | None = None,
    *,
    edge_low: int = 50,
    edge_high: int = 150,
) -> float:
    """
    Mean L2 pixel distance from ``T_hat``-projected LiDAR to PseudoCal Canny.

    Uses :func:`canny_edge_mask` at the same hysteresis as the pseudo-LiDAR
    keep-mask (``low=50``, ``high=150``) with ``dilate=0`` so the distance is
    to the edge pixels themselves, not a dilated band. Returns NaN if nothing
    projects into the image or the image has no edges.
    """
    cfg = cfg or NIDConfig()
    # canny_edge_mask is True *off* edge; invert to mark Canny pixels.
    on_edge = ~canny_edge_mask(image_rgb, low=edge_low, high=edge_high, dilate=0)
    if not bool(on_edge.any()):
        return float("nan")
    # OpenCV distanceTransform: distance to nearest zero. Put zeros on edges.
    canvas = np.where(on_edge, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
    u, v, _, _, keep = project_lidar_indexed(
        pcl, T_hat.matrix, K, cfg.min_depth, cfg.max_depth, image_hw=dist.shape[:2]
    )
    if int(keep.sum()) < cfg.min_points:
        return float("nan")
    ui = np.clip(np.floor(u[keep]).astype(np.int64), 0, dist.shape[1] - 1)
    vi = np.clip(np.floor(v[keep]).astype(np.int64), 0, dist.shape[0] - 1)
    return float(dist[vi, ui].mean())


def nid_update_se3(T_nid: Transform, T_cascade: Transform) -> float:
    """SE(3) magnitude of ``T_NID · T_cascade⁻¹`` (the NID update)."""
    return se3_magnitude(T_nid @ T_cascade.inverse())


@dataclass
class GateThresholds:
    """Val-fitted abstain thresholds for the E2 fusion-safe gate (no GT)."""

    tau_nid_photometric: float
    tau_se3: float
    rule: str
    n_val: int
    n_val_positive: int
    percentile: float = VAL_PERCENTILE
    rot_max_deg: float = VAL_ROT_MAX_DEG
    trans_max_cm: float = VAL_TRANS_MAX_CM

    def to_dict(self) -> dict:
        return asdict(self)

    def pass_frame(self, nid_photometric: float, se3_mag: float) -> bool:
        """
        True = fusion-safe (do not abstain).

        Inputs are GT-free: photometric NID(image, LiDAR | T_hat) and
        se3(T_NID T_cascade⁻¹). ``nid_vs_gt`` must never be passed here.
        """
        if not np.isfinite(nid_photometric) or not np.isfinite(se3_mag):
            return False
        return nid_photometric <= self.tau_nid_photometric and se3_mag <= self.tau_se3


def _percentile(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return float("inf")
    return float(np.percentile(values, q))


def fit_gate_thresholds(val_rows: list[dict]) -> GateThresholds:
    """
    Fit ``(τ_nid_photometric, τ_se3)`` on val. Both signals are GT-free.

    Rule (documented for the paper): among val frames whose post-NID pose
    satisfies rot MAE < 2° **and** trans MAE < 20 cm, take the 95th percentile
    of photometric ``NID(image, LiDAR | T_hat)`` and of ``se3_nid_update``.
    A test frame **passes** iff both signals are ≤ those percentiles (abstain
    if either exceeds). ``nid_vs_gt`` is ignored.

    Fallback if fewer than :data:`MIN_VAL_POSITIVES` accurate val frames:
    the same percentiles over *all* val frames, recorded in ``rule``.
    """
    if not val_rows:
        raise ValueError(
            "E2 fusion-safe gate needs a val split to set thresholds "
            "(KITTI-C2L train.parquet sequence 07, or pass --val-limit)."
        )
    nids = np.array([float(r["nid_photometric_after"]) for r in val_rows], dtype=np.float64)
    se3s = np.array([float(r["se3_nid_update"]) for r in val_rows], dtype=np.float64)
    good = np.array(
        [
            float(r["rot_mae_deg"]) < VAL_ROT_MAX_DEG
            and float(r["trans_mae_cm"]) < VAL_TRANS_MAX_CM
            for r in val_rows
        ]
    )
    n_pos = int(good.sum())
    if n_pos >= MIN_VAL_POSITIVES:
        used = good
        rule = (
            f"95th percentile of photometric NID(image, LiDAR | T_hat) and "
            f"se3(T_NID T_cascade^{{-1}}) on val frames with post-NID rot MAE < "
            f"{VAL_ROT_MAX_DEG:g}° and trans MAE < {VAL_TRANS_MAX_CM:g} cm "
            f"(n_positive={n_pos}/{len(val_rows)}). "
            f"Test frame passes iff nid_photometric ≤ τ_nid AND se3 ≤ τ_se3. "
            f"nid_vs_gt is diagnostic only and is not a gate input."
        )
    else:
        used = np.ones(len(val_rows), dtype=bool)
        rule = (
            f"Fallback: fewer than {MIN_VAL_POSITIVES} val frames inside "
            f"{VAL_ROT_MAX_DEG:g}°/{VAL_TRANS_MAX_CM:g} cm, so τ is the 95th "
            f"percentile over all {len(val_rows)} val frames. "
            f"Test frame passes iff nid_photometric ≤ τ_nid AND se3 ≤ τ_se3. "
            f"nid_vs_gt is diagnostic only and is not a gate input."
        )
    finite = used & np.isfinite(nids) & np.isfinite(se3s)
    return GateThresholds(
        tau_nid_photometric=_percentile(nids[finite], VAL_PERCENTILE),
        tau_se3=_percentile(se3s[finite], VAL_PERCENTILE),
        rule=rule,
        n_val=len(val_rows),
        n_val_positive=n_pos,
    )


def e2_extra_columns(
    image_rgb: np.ndarray,
    pcl: np.ndarray,
    T_hat: Transform,
    T_gt: Transform,
    T_cascade: Transform,
    K: np.ndarray,
    cfg: NIDConfig | None = None,
) -> dict[str, float]:
    """E2 numbers: diagnostic ``nid_vs_gt``, Canny distance, plus GT-free gate signals."""
    cfg = cfg or NIDConfig()
    nid_gt = nid_vs_gt_projection(image_rgb, pcl, T_hat, T_gt, K, cfg)
    nid_photo = nid_cost(image_rgb, pcl, T_hat, K, cfg)
    pte = mean_point_to_edge_px(image_rgb, pcl, T_hat, K, cfg)
    se3 = nid_update_se3(T_hat, T_cascade)
    rot, trans = pose_errors(T_hat, T_gt)
    return {
        "nid_vs_gt": nid_gt,  # diagnostic only — not a gate input
        "nid_photometric_after": nid_photo,
        "mean_point_to_edge_px": pte,
        "se3_nid_update": se3,
        "rot_mae_deg": rot,
        "trans_mae_cm": trans,
    }
