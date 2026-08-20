"""
Classical 6-DoF photometric refine via Normalized Information Distance (NID).

This is the *direct* half of the ICRA 2027 BEV-to-Direct method: after the frozen
learned cascade (PseudoPillars → UniCal-M → UniCal-S) has handed off into a
photometric basin (paper residual SOTA is ±5°), a CPU optimiser nudges the
LiDAR→camera extrinsic by maximising the statistical dependence between the
camera image and the projected LiDAR.

Formulation (Pandey et al., AAAI 2012 / JFR 2015; NID as used in photometric
LiDAR–camera registration, e.g. Koide-style *direct* calib — **not** their ROS
package):

    X = camera grayscale intensity in [0, 1]  (optional: Sobel edge magnitude)
    Y = LiDAR reflectivity / intensity in [0, 1]  (fallback: inverse depth)

Each in-bounds projected LiDAR point contributes one sample pair (X_i, Y_i).
Mutual information and NID are estimated from a 2-D histogram:

    I(X; Y)  = H(X) + H(Y) − H(X, Y)
    NID(X, Y) = 2 − (H(X) + H(Y)) / H(X, Y)     ∈ [0, 1]

Minimising NID is equivalent to maximising MI (H(X, Y) is the joint entropy).
NID = 0 for a deterministic relationship, NID = 1 for independence.

The 6-DoF update is parameterised as a small Euler+translation delta
``T_δ`` (XYZ / sxyz, metres + radians) around the current estimate:

    T ← T_δ(x) · T_current    with    |r| ≤ rot_bound,  |t| ≤ trans_bound

Optimisation is derivative-free Nelder–Mead by default (histogram scores are
piecewise-constant); L-BFGS-B with finite-difference gradients is selectable.
This refine is **not** a replacement for PseudoPillars' ±180° capture range —
outside the photometric basin the histogram is essentially uninformative.

Pure numpy + scipy. The ``device`` argument on :class:`NIDRefineStage` is
ignored (CPU only).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import Bounds, minimize
from unical.utils.transform import Transform

from pseudocal.cascade.runner import RawSample

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Information-theoretic score
# ---------------------------------------------------------------------------


def entropy_from_prob(p: np.ndarray) -> float:
    """Shannon entropy (nats) of a discrete distribution, ignoring zeros."""
    p = np.asarray(p, dtype=np.float64).ravel()
    p = p[p > _EPS]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log(p)))


def nid_from_pairs(x: np.ndarray, y: np.ndarray, n_bins: int = 32) -> float:
    """
    Normalized information distance between two 1-D sample arrays in ``[0, 1]``.

    Returns 1.0 when there are too few samples to form a histogram.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 8 or y.size != x.size:
        return 1.0
    x = np.clip(x, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)
    hist, _, _ = np.histogram2d(x, y, bins=int(n_bins), range=[[0.0, 1.0], [0.0, 1.0]])
    n = hist.sum()
    if n < 8:
        return 1.0
    pxy = hist / n
    hx = entropy_from_prob(pxy.sum(axis=1))
    hy = entropy_from_prob(pxy.sum(axis=0))
    hxy = entropy_from_prob(pxy)
    if hxy < _EPS:
        return 0.0
    nid = 2.0 - (hx + hy) / hxy
    return float(np.clip(nid, 0.0, 1.0))


def mutual_information_from_pairs(x: np.ndarray, y: np.ndarray, n_bins: int = 32) -> float:
    """Histogram MI in nats; companion to :func:`nid_from_pairs`."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 8 or y.size != x.size:
        return 0.0
    x = np.clip(x, 0.0, 1.0)
    y = np.clip(y, 0.0, 1.0)
    hist, _, _ = np.histogram2d(x, y, bins=int(n_bins), range=[[0.0, 1.0], [0.0, 1.0]])
    n = hist.sum()
    if n < 8:
        return 0.0
    pxy = hist / n
    hx = entropy_from_prob(pxy.sum(axis=1))
    hy = entropy_from_prob(pxy.sum(axis=0))
    hxy = entropy_from_prob(pxy)
    return float(max(0.0, hx + hy - hxy))


# ---------------------------------------------------------------------------
# Features + projection
# ---------------------------------------------------------------------------


def image_feature_map(image_rgb: np.ndarray, mode: str = "grayscale") -> np.ndarray:
    """
    (H, W) float32 feature in ``[0, 1]``.

    * ``grayscale`` — Rec. 601 luma (Pandey intensity–intensity).
    * ``edge`` — Sobel gradient magnitude, max-normalised (Levinson/Thrun-style).
    """
    if image_rgb.ndim == 2:
        gray = image_rgb.astype(np.float32)
        if gray.max() > 1.5:
            gray = gray / 255.0
    else:
        rgb = image_rgb.astype(np.float32)
        if rgb.max() > 1.5:
            rgb = rgb / 255.0
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gray = np.clip(gray, 0.0, 1.0).astype(np.float32)
    if mode == "grayscale":
        return gray
    if mode != "edge":
        raise ValueError(f"Unknown image feature {mode!r}; expected 'grayscale' or 'edge'")
    g8 = (gray * 255.0).astype(np.uint8)
    gx = cv2.Sobel(g8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g8, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    peak = float(mag.max())
    return mag / peak if peak > _EPS else mag


def _minmax01(values: np.ndarray) -> np.ndarray:
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < _EPS:
        return np.zeros_like(values, dtype=np.float64)
    return (values - lo) / (hi - lo)


def lidar_feature_values(
    depth: np.ndarray,
    intensity: np.ndarray | None,
    mode: str = "intensity",
) -> np.ndarray:
    """
    Per-point LiDAR feature in ``[0, 1]``.

    * ``intensity`` — reflectivity; falls back to inverse depth if missing or
      constant (KITTI scans with a dead intensity channel).
    * ``depth`` — inverse depth ``1/z`` (closer points → larger values).
    """
    depth = np.asarray(depth, dtype=np.float64).ravel()
    inv_depth = 1.0 / np.clip(depth, _EPS, None)
    if mode == "depth":
        return _minmax01(inv_depth)
    if mode != "intensity":
        raise ValueError(f"Unknown LiDAR feature {mode!r}; expected 'intensity' or 'depth'")
    if intensity is None:
        return _minmax01(inv_depth)
    inten = np.asarray(intensity, dtype=np.float64).ravel()
    if inten.size != depth.size or float(np.ptp(inten)) < _EPS:
        return _minmax01(inv_depth)
    # Percentile clip then min-max — KITTI intensity is typically already in [0, 1]
    # but Velodyne returns can spike.
    lo, hi = np.percentile(inten, [1.0, 99.0])
    if hi - lo < _EPS:
        return _minmax01(inv_depth)
    return np.clip((inten - lo) / (hi - lo), 0.0, 1.0)


def project_lidar_indexed(
    pcl: np.ndarray,
    T: np.ndarray,
    K: np.ndarray,
    min_depth: float = 2.0,
    max_depth: float = 80.0,
    image_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Project every LiDAR point with ``T`` (LiDAR→camera) and ``K``.

    Returns ``(u, v, depth, intensity, keep)`` each of length ``N``. Invalid
    points have ``keep=False`` and NaN ``u, v``. Used for corresponding
    predicted vs GT projections; the refine cost still uses the filtered
    :func:`project_lidar_samples` path unchanged.
    """
    pcl = np.asarray(pcl, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    n = len(pcl)
    xyz_h = np.concatenate([pcl[:, :3], np.ones((n, 1), dtype=np.float64)], axis=1).T
    cam = T @ xyz_h
    z = cam[2]
    img = K @ cam[:3]
    valid = z > min_depth
    u = np.full(n, np.nan, dtype=np.float64)
    v = np.full(n, np.nan, dtype=np.float64)
    u[valid] = img[0, valid] / z[valid]
    v[valid] = img[1, valid] / z[valid]
    intensity = pcl[:, 3] if pcl.shape[1] >= 4 else np.zeros(n, dtype=np.float64)
    keep = valid & (z < max_depth)
    if image_hw is not None:
        h, w = image_hw
        keep &= (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
    return u, v, z, intensity, keep


def project_lidar_samples(
    pcl: np.ndarray,
    T: np.ndarray,
    K: np.ndarray,
    min_depth: float = 2.0,
    max_depth: float = 80.0,
    image_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Project LiDAR points with ``T`` (LiDAR→camera) and ``K``.

    Returns ``(u, v, depth, intensity)`` for in-bounds, in-front points.
    ``u, v`` are pixel coordinates at the resolution of ``image_hw`` if given,
    otherwise in the intrinsic's native pixel space (caller must pass ``(H, W)``
    to filter to an image).
    """
    u, v, z, intensity, keep = project_lidar_indexed(pcl, T, K, min_depth, max_depth, image_hw)
    return u[keep], v[keep], z[keep], intensity[keep]


def sample_image_at(feature: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Nearest-neighbour image samples (standard for histogram MI)."""
    h, w = feature.shape[:2]
    ui = np.clip(np.floor(u).astype(np.int64), 0, w - 1)
    vi = np.clip(np.floor(v).astype(np.int64), 0, h - 1)
    return feature[vi, ui].astype(np.float64)


# ---------------------------------------------------------------------------
# Cost + optimiser
# ---------------------------------------------------------------------------


@dataclass
class NIDConfig:
    """Hyperparameters for the photometric NID refine (all CPU)."""

    n_bins: int = 32
    image_feature: str = "grayscale"  # grayscale | edge
    lidar_feature: str = "intensity"  # intensity | depth
    method: str = "Nelder-Mead"  # Nelder-Mead | L-BFGS-B
    maxiter: int = 80
    rot_bound_deg: float = 5.0
    trans_bound_m: float = 0.20
    min_depth: float = 2.0
    max_depth: float = 80.0
    max_points: int = 8192
    min_points: int = 32
    seed: int = 0


def nid_cost(
    image_rgb: np.ndarray,
    pcl: np.ndarray,
    T: np.ndarray | Transform,
    K: np.ndarray,
    cfg: NIDConfig | None = None,
    *,
    image_feat: np.ndarray | None = None,
    point_index: np.ndarray | None = None,
) -> float:
    """NID between the image feature and the LiDAR feature under ``T``."""
    cfg = cfg or NIDConfig()
    T_mat = T.matrix if isinstance(T, Transform) else np.asarray(T, dtype=np.float64)
    feat = image_feat if image_feat is not None else image_feature_map(image_rgb, cfg.image_feature)
    cloud = pcl if point_index is None else pcl[point_index]
    u, v, z, inten = project_lidar_samples(
        cloud, T_mat, K, cfg.min_depth, cfg.max_depth, image_hw=feat.shape[:2]
    )
    if u.size < cfg.min_points:
        return 1.0
    x = sample_image_at(feat, u, v)
    y = lidar_feature_values(z, inten, cfg.lidar_feature)
    return nid_from_pairs(x, y, n_bins=cfg.n_bins)


def _delta_transform(x: np.ndarray) -> Transform:
    """``x = [rx, ry, rz, tx, ty, tz]`` (rad, m) → ``Transform``."""
    rot = np.asarray(x[:3], dtype=np.float32)
    trans = np.asarray(x[3:], dtype=np.float32)
    return Transform.from_euler(trans, rot)


def refine_extrinsic(
    image_rgb: np.ndarray,
    pcl: np.ndarray,
    T_init: Transform,
    K: np.ndarray,
    cfg: NIDConfig | None = None,
) -> tuple[Transform, float, float]:
    """
    Minimise NID over a bounded 6-DoF delta around ``T_init``.

    Returns ``(T_refined, nid_before, nid_after)``.
    """
    cfg = cfg or NIDConfig()
    feat = image_feature_map(image_rgb, cfg.image_feature)
    rng = np.random.default_rng(cfg.seed)
    if len(pcl) > cfg.max_points:
        index = rng.choice(len(pcl), size=cfg.max_points, replace=False)
    else:
        index = None

    def cost_of(T: Transform) -> float:
        return nid_cost(image_rgb, pcl, T, K, cfg, image_feat=feat, point_index=index)

    nid_before = cost_of(T_init)
    if cfg.maxiter <= 0:
        return T_init, nid_before, nid_before

    rot_b = float(np.deg2rad(cfg.rot_bound_deg))
    trans_b = float(cfg.trans_bound_m)
    bounds = Bounds(
        [-rot_b, -rot_b, -rot_b, -trans_b, -trans_b, -trans_b],
        [rot_b, rot_b, rot_b, trans_b, trans_b, trans_b],
    )
    t_current = T_init

    def objective(x: np.ndarray) -> float:
        T = _delta_transform(x) @ t_current
        return cost_of(T)

    x0 = np.zeros(6, dtype=np.float64)
    options: dict = {"maxiter": int(cfg.maxiter)}
    if cfg.method == "Nelder-Mead":
        options.update({"xatol": 1e-4, "fatol": 1e-5, "disp": False})
    result = minimize(
        objective,
        x0,
        method=cfg.method,
        bounds=bounds,
        options=options,
    )
    T_refined = _delta_transform(result.x) @ t_current
    nid_after = cost_of(T_refined)
    # Never hand back a worse pose than we started from (noisy histogram).
    if not np.isfinite(nid_after) or nid_after > nid_before:
        return t_current, nid_before, nid_before
    return T_refined, nid_before, nid_after


class NIDRefineStage:
    """
    Cascade stage: photometric NID refine around the current extrinsic.

    Predicts the residual decalibration ``D`` such that
    ``D⁻¹ · T_current`` is the NID-refined pose, matching
    :class:`~pseudocal.cascade.runner.CascadeCalibrator`'s composition rule.
    """

    name = "NID"

    def __init__(self, cfg: NIDConfig | None = None, **overrides: object) -> None:
        base = cfg or NIDConfig()
        if overrides:
            for key, value in overrides.items():
                if not hasattr(base, key):
                    raise TypeError(f"Unknown NIDConfig field {key!r}")
                setattr(base, key, value)
        self.cfg = base

    def predict(self, raw: RawSample, T_current: Transform, device: object) -> Transform:
        del device  # CPU-only; kept to satisfy CascadeStage.
        T_opt, _, _ = refine_extrinsic(raw.image_rgb, raw.pcl, T_current, raw.K, self.cfg)
        # D⁻¹ @ T_current = T_opt  ⇒  D = T_current @ T_opt⁻¹
        return T_current @ T_opt.inverse()
