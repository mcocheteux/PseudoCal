"""
ICRA 2027 BEV-to-Direct experiments (E0–E3). Laptop-safe, no training.

E0  cascade vs UniCal++-only (no PseudoPillars) on the same KITTI-C2L init
E1  extreme-range stress (±180° yaw on T_gt)
E2  NID refine from identity / PseudoPillars-only / full cascade
    + extra columns (cached next to E2):
      nid_vs_gt (diagnostic), mean_point_to_edge_px,
      fusion_safe (val-gated on photometric NID + SE(3), no GT)
E3  stage ablation + ms/frame (CPU/MPS timing)

Learned forwards are frozen and cached. Missing KITTI-C2L / checkpoints
raise :class:`MissingLocalDataError` with the expected local paths.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as L
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from unical.utils.metrics import CalibMetrics
from unical.utils.transform import Transform

from pseudocal.cascade.c2l import load_c2l_raw_samples
from pseudocal.cascade.cache import ForwardCache
from pseudocal.cascade.downstream import (
    GateThresholds,
    e2_extra_columns,
    fit_gate_thresholds,
)
from pseudocal.cascade.local_data import (
    EXPECTED_PATHS,
    default_paths,
    require_checkpoints,
    require_depth_checkpoint,
)
from pseudocal.cascade.nid_refine import NIDConfig, NIDRefineStage, nid_cost, refine_extrinsic
from pseudocal.cascade.runner import (
    CascadeCalibrator,
    CascadeTrace,
    PseudoPillarsStage,
    RawSample,
    StageTrace,
    UniCalRefineStage,
    pose_errors,
    resolve_device,
)


def _config_dir() -> str:
    for candidate in (Path.cwd() / "configs", Path(__file__).resolve().parents[3] / "configs"):
        if candidate.is_dir():
            return str(candidate.resolve())
    raise FileNotFoundError("Hydra configs/ directory not found (run from the repo root).")


PIPELINE_STAGES: dict[str, tuple[str, ...]] = {
    "full": ("PseudoPillars", "UniCal-M", "UniCal-S"),
    "unical": ("UniCal-M", "UniCal-S"),
    "pp_only": ("PseudoPillars",),
}
E2_INITS: tuple[str, ...] = ("identity", "pp_only", "full")
LEARNED_CKPT_STAGES = ("pseudopillars", "unical_m", "unical_s")
SMOKE_LIMIT = 8
PAPER_DEPTH = "depth_anything"


def _metrics_summary(preds: list[Transform], gts: list[Transform]) -> dict[str, float]:
    m = CalibMetrics()
    for p, g in zip(preds, gts, strict=True):
        m.add(p, g)
    return m.all_metrics()


def _cell(obj: object) -> object:
    """CSV/JSON cell: numpy scalars → Python, non-finite floats → None."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def write_results(stem: str | Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    """Write ``<stem>.json`` and ``<stem>.csv`` (rows from ``payload['rows']``)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    json_path = stem.with_suffix(".json")
    csv_path = stem.with_suffix(".csv")
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_cell))
    rows: list[dict] = list(payload.get("rows") or [])
    if rows:
        keys: list[str] = []
        for row in rows:
            for k in row:
                if k not in keys:
                    keys.append(k)
        with csv_path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: _cell(row[k]) if k in row else "" for k in keys})
    else:
        csv_path.write_text("")
    return json_path, csv_path


def load_stage_weights(
    model: L.LightningModule, ckpt: str | Path | None, device: torch.device
) -> L.LightningModule:
    if ckpt:
        state = torch.load(str(ckpt), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        del missing
        leaked = [k for k in unexpected if not k.startswith("depth.")]
        if leaked:
            raise RuntimeError(f"Unexpected checkpoint keys for {type(model).__name__}: {leaked}")
    return model.to(device).eval()


def compose_cascade_cfg(
    kitti_raw: str | Path,
    *,
    depth: str = PAPER_DEPTH,
    accelerator: str = "auto",
    depth_model_id: str | Path | None = None,
    local_files_only: bool = True,
) -> Any:
    """Hydra compose of ``configs/cascade.yaml``. Paper path never downloads depth."""
    overrides = [
        f"data_dir={kitti_raw}",
        f"depth={depth}",
        f"accelerator={accelerator}",
    ]
    if depth == PAPER_DEPTH:
        overrides.append(f"depth.local_files_only={str(local_files_only).lower()}")
        if depth_model_id is not None:
            overrides.append(f"depth.model_id={depth_model_id}")
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=_config_dir(), version_base="1.3"):
        return compose(config_name="cascade", overrides=overrides)


def build_learned_stages(
    cfg: Any,
    ckpts: dict[str, Path],
    device: torch.device,
) -> dict[str, Any]:
    """Instantiate frozen PseudoPillars / UniCal-M / UniCal-S (eval, no_grad)."""
    pseudo = load_stage_weights(instantiate(cfg.pseudopillars), ckpts["pseudopillars"], device)
    unical_m = load_stage_weights(instantiate(cfg.unical_m), ckpts["unical_m"], device)
    unical_s = load_stage_weights(instantiate(cfg.unical_s), ckpts["unical_s"], device)
    preprocessor = instantiate(cfg.preprocessor)
    return {
        "PseudoPillars": PseudoPillarsStage(
            pseudo,
            width=cfg.dataset.width,
            height=cfg.dataset.height,
            edge_low=cfg.dataset.edge_low,
            edge_high=cfg.dataset.edge_high,
            edge_dilate=cfg.dataset.edge_dilate,
        ),
        "UniCal-M": UniCalRefineStage(unical_m, preprocessor, name="UniCal-M"),
        "UniCal-S": UniCalRefineStage(unical_s, preprocessor, name="UniCal-S"),
    }


@dataclass
class ExperimentPaths:
    kitti_raw: Path
    kitti_c2l: Path
    ckpt_dir: Path
    cache_dir: Path
    depth_ckpt: Path = field(default_factory=lambda: default_paths()["depth_ckpt"])

    @classmethod
    def resolve(
        cls,
        kitti_raw: str | Path | None = None,
        kitti_c2l: str | Path | None = None,
        ckpt_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        depth_ckpt: str | Path | None = None,
    ) -> ExperimentPaths:
        defaults = default_paths()
        return cls(
            kitti_raw=Path(kitti_raw) if kitti_raw else defaults["kitti_raw"],
            kitti_c2l=Path(kitti_c2l) if kitti_c2l else defaults["kitti_c2l"],
            ckpt_dir=Path(ckpt_dir) if ckpt_dir else defaults["ckpt_dir"],
            cache_dir=Path(cache_dir) if cache_dir else defaults["cache_dir"],
            depth_ckpt=Path(depth_ckpt) if depth_ckpt else defaults["depth_ckpt"],
        )


class ExperimentRunner:
    """Shared E0–E3 machinery: C2L load, forward cache, optional frozen stages."""

    def __init__(
        self,
        paths: ExperimentPaths,
        *,
        device: torch.device | str = "auto",
        depth: str = PAPER_DEPTH,
        nid_cfg: NIDConfig | None = None,
        force_forward: bool = False,
        seed: int = 42,
    ) -> None:
        self.paths = paths
        self.device = resolve_device(device if isinstance(device, str) else str(device))
        self.depth = depth
        self.nid_cfg = nid_cfg or NIDConfig()
        self.force_forward = force_forward
        self.seed = seed
        self.cache = ForwardCache(paths.cache_dir)
        self._stages: dict[str, Any] | None = None
        self.nid_stage = NIDRefineStage(self.nid_cfg)

    def load_split(
        self,
        split: str,
        limit: int | None,
        *,
        sequences: set[str] | None = None,
        exclude_sequences: set[str] | None = None,
        c2l_stages: set[int] | None = None,
    ) -> list[RawSample]:
        return load_c2l_raw_samples(
            self.paths.kitti_c2l,
            self.paths.kitti_raw,
            split=split,
            limit=limit,
            stages=c2l_stages,
            sequences=sequences,
            exclude_sequences=exclude_sequences,
        )

    def _ensure_learned(self, needed: tuple[str, ...]) -> dict[str, Any]:
        if self._stages is not None:
            return self._stages
        ckpts = require_checkpoints(self.paths.ckpt_dir, LEARNED_CKPT_STAGES)
        depth_model_id = None
        if self.depth == PAPER_DEPTH:
            depth_model_id = require_depth_checkpoint(self.paths.depth_ckpt)
        cfg = compose_cascade_cfg(
            self.paths.kitti_raw,
            depth=self.depth,
            depth_model_id=depth_model_id,
            local_files_only=self.depth == PAPER_DEPTH,
        )
        self._stages = build_learned_stages(cfg, ckpts, self.device)
        del needed
        for stage in self._stages.values():
            if hasattr(stage, "model"):
                stage.model.eval()
                for p in stage.model.parameters():
                    p.requires_grad_(False)
        return self._stages

    def run_pipeline(self, raw: RawSample, pipeline: str) -> CascadeTrace:
        """Replay cached T_after when present; otherwise frozen forwards + cache write."""
        names = PIPELINE_STAGES[pipeline]
        sid = raw.sample_id or "frame"
        cached_hit = (not self.force_forward) and self.cache.has_forward(pipeline, sid)
        if cached_hit:
            hit = self.cache.load_forward(pipeline, sid)
            T = raw.T_init
            records = []
            for name in names:
                T_after = hit["T_after"][name]
                residual = T @ T_after.inverse()
                records.append(
                    StageTrace(
                        name=name,
                        residual=residual,
                        T_after=T_after,
                        elapsed_ms=float(hit["elapsed_ms"].get(name, 0.0)),
                    )
                )
                T = T_after
            trace = CascadeTrace(T_init=raw.T_init, T_final=T, stages=records)
            trace._from_cache = True  # type: ignore[attr-defined]
            return trace

        stages = self._ensure_learned(names)
        cal = CascadeCalibrator([stages[n] for n in names], device=self.device)
        trace = cal.calibrate_traced(raw)
        self.cache.save_forward(
            pipeline,
            sid,
            T_init=raw.T_init,
            T_gt=raw.T_gt,
            K=raw.K,
            T_after={rec.name: rec.T_after for rec in trace.stages},
            elapsed_ms=trace.elapsed_ms(),
        )
        return trace

    def T_for_e2_init(self, raw: RawSample, e2_init: str) -> tuple[Transform, str]:
        """Return the pose NID starts from, and the learned pipeline that produced it."""
        if e2_init == "identity":
            return raw.T_init, "identity"
        if e2_init == "pp_only":
            return self.run_pipeline(raw, "pp_only").T_final, "pp_only"
        if e2_init == "full":
            return self.run_pipeline(raw, "full").T_final, "full"
        raise ValueError(f"Unknown E2 init {e2_init!r}")

    def run_nid(self, raw: RawSample, T_start: Transform) -> tuple[Transform, float, float]:
        return refine_extrinsic(raw.image_rgb, raw.pcl, T_start, raw.K, self.nid_cfg)


def _row_base(raw: RawSample, extra: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sample_id": raw.sample_id,
        "sequence": raw.sequence,
        "c2l_stage": raw.c2l_stage,
    }
    out.update(extra)
    return out


def run_e0(runner: ExperimentRunner, raws: list[RawSample]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    summaries: dict[str, list[tuple[Transform, Transform]]] = {"full": [], "unical": []}
    for raw in raws:
        for pipeline in ("full", "unical"):
            trace = runner.run_pipeline(raw, pipeline)
            rot, trans = pose_errors(trace.T_final, raw.T_gt)
            rows.append(
                _row_base(
                    raw,
                    {
                        "pipeline": pipeline,
                        "rot_mae_deg": rot,
                        "trans_mae_cm": trans,
                        "ms_total": sum(trace.elapsed_ms().values()),
                        "cached": bool(getattr(trace, "_from_cache", False)),
                    },
                )
            )
            summaries[pipeline].append((trace.T_final, raw.T_gt))
    return {
        "experiment": "E0",
        "description": "Full cascade (PseudoPillars→UniCal-M→UniCal-S) vs UniCal++-only on the same KITTI-C2L init.",
        "n": len(raws),
        "device": str(runner.device),
        "rows": rows,
        "summary": {
            name: _metrics_summary([p for p, _ in pairs], [g for _, g in pairs])
            for name, pairs in summaries.items()
            if pairs
        },
        "expected_paths": EXPECTED_PATHS,
    }


def _with_extreme_yaw(raw: RawSample, yaw_rad: float) -> RawSample:
    T_init = (
        Transform.from_euler(
            np.zeros(3, dtype=np.float32), np.array([0.0, 0.0, yaw_rad], dtype=np.float32)
        )
        @ raw.T_gt
    )
    return replace(
        raw, T_init=T_init, sample_id=f"{raw.sample_id}__yaw{int(round(np.degrees(yaw_rad)))}"
    )


def run_e1(
    runner: ExperimentRunner, raws: list[RawSample], rng: np.random.Generator
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    preds: list[Transform] = []
    gts: list[Transform] = []
    stressed: list[RawSample] = []
    for raw in raws:
        yaw = float(rng.uniform(-np.pi, np.pi))
        sample = _with_extreme_yaw(raw, yaw)
        stressed.append(sample)
        trace = runner.run_pipeline(sample, "full")
        rot, trans = pose_errors(trace.T_final, sample.T_gt)
        rows.append(
            _row_base(
                sample,
                {
                    "pipeline": "full",
                    "yaw_init_deg": float(np.degrees(yaw)),
                    "rot_mae_deg": rot,
                    "trans_mae_cm": trans,
                    "ms_total": sum(trace.elapsed_ms().values()),
                },
            )
        )
        preds.append(trace.T_final)
        gts.append(sample.T_gt)
    return {
        "experiment": "E1",
        "description": "Extreme-range stress: T_init = Rz(U[-180°, 180°]) · T_gt, full PseudoCal cascade.",
        "n": len(stressed),
        "device": str(runner.device),
        "rows": rows,
        "summary": _metrics_summary(preds, gts) if preds else {},
        "expected_paths": EXPECTED_PATHS,
    }


def _e2_row(
    runner: ExperimentRunner,
    raw: RawSample,
    e2_init: str,
    split: str,
    gate: GateThresholds | None,
) -> dict[str, Any]:
    sid = raw.sample_id or "frame"
    T_cascade, _pipeline = runner.T_for_e2_init(raw, e2_init)
    if not runner.force_forward and runner.cache.has_e2(e2_init, sid):
        hit = runner.cache.load_e2(e2_init, sid)
        T_nid = hit["T_nid"]
        cols = hit["columns"]
        cached_e2 = True
        if "nid_photometric_after" not in cols:
            cols["nid_photometric_after"] = nid_cost(
                raw.image_rgb, raw.pcl, T_nid, raw.K, runner.nid_cfg
            )
    else:
        T_nid, nid_before, nid_after = runner.run_nid(raw, T_cascade)
        cols = e2_extra_columns(
            raw.image_rgb, raw.pcl, T_nid, raw.T_gt, T_cascade, raw.K, runner.nid_cfg
        )
        cols["nid_photometric_before"] = nid_before
        cols["nid_photometric_after"] = nid_after
        runner.cache.save_e2(e2_init, sid, T_cascade=T_cascade, T_nid=T_nid, columns=cols)
        cached_e2 = False
    fusion = None
    if gate is not None:
        fusion = bool(gate.pass_frame(cols["nid_photometric_after"], cols["se3_nid_update"]))
    return _row_base(
        raw,
        {
            "split": split,
            "e2_init": e2_init,
            "cached_e2": cached_e2,
            "fusion_safe": fusion,
            **cols,
        },
    )


def run_e2(
    runner: ExperimentRunner,
    test: list[RawSample],
    val: list[RawSample],
    *,
    inits: tuple[str, ...] = E2_INITS,
) -> dict[str, Any]:
    # Fit the gate on the method (full cascade → NID) using val, then apply to test.
    val_rows = [_e2_row(runner, raw, "full", "val", gate=None) for raw in val]
    gate = fit_gate_thresholds(val_rows)
    runner.cache.save_gate(gate.to_dict())
    # Re-stamp val fusion_safe now that τ is known.
    for row in val_rows:
        row["fusion_safe"] = gate.pass_frame(row["nid_photometric_after"], row["se3_nid_update"])

    rows: list[dict[str, Any]] = list(val_rows)
    for raw in test:
        for e2_init in inits:
            rows.append(_e2_row(runner, raw, e2_init, "test", gate))

    test_full = [r for r in rows if r["split"] == "test" and r["e2_init"] == "full"]
    n_pass = sum(1 for r in test_full if r.get("fusion_safe"))
    summaries: dict[str, Any] = {}
    for e2_init in inits:
        sub = [r for r in rows if r["split"] == "test" and r["e2_init"] == e2_init]
        if not sub:
            continue
        summaries[e2_init] = {
            "n": len(sub),
            "rot/global/MAE": float(np.mean([r["rot_mae_deg"] for r in sub])),
            "trans/global/MAE": float(np.mean([r["trans_mae_cm"] for r in sub])),
            "nid_vs_gt/mean": float(np.nanmean([r["nid_vs_gt"] for r in sub])),
            "mean_point_to_edge_px/mean": float(
                np.nanmean([r["mean_point_to_edge_px"] for r in sub])
            ),
            "fusion_safe_rate": float(np.mean([r["fusion_safe"] for r in sub])),
        }

    return {
        "experiment": "E2",
        "description": (
            "NID refine from identity / PseudoPillars-only / full cascade. "
            "Extra columns (cached under cache/e2/): nid_vs_gt (diagnostic only, "
            "T_hat vs GT projection), mean_point_to_edge_px (PseudoCal Canny), "
            "fusion_safe (val-gated on photometric NID(image, LiDAR | T_hat) and "
            "se3(T_NID T_cascade^{-1}); nid_vs_gt is never a gate input)."
        ),
        "n_test": len(test),
        "n_val": len(val),
        "device": str(runner.device),
        "gate": {
            **gate.to_dict(),
            "test_n_full": len(test_full),
            "test_n_pass": n_pass,
            "test_pass_rate": (n_pass / len(test_full)) if test_full else None,
        },
        "rows": rows,
        "summary": summaries,
        "expected_paths": EXPECTED_PATHS,
    }


def run_e3(runner: ExperimentRunner, raws: list[RawSample]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    stage_ms: dict[str, list[float]] = {}
    for raw in raws:
        trace = runner.run_pipeline(raw, "full")
        t_nid0 = time.perf_counter()
        T_nid, _, _ = runner.run_nid(raw, trace.T_final)
        nid_ms = (time.perf_counter() - t_nid0) * 1000.0
        rot_c, trans_c = pose_errors(trace.T_final, raw.T_gt)
        rot_n, trans_n = pose_errors(T_nid, raw.T_gt)
        per = trace.elapsed_ms()
        per["NID"] = nid_ms
        for name, ms in per.items():
            stage_ms.setdefault(name, []).append(ms)
        row = _row_base(
            raw,
            {
                "pipeline": "full+NID",
                "rot_mae_deg_cascade": rot_c,
                "trans_mae_cm_cascade": trans_c,
                "rot_mae_deg_nid": rot_n,
                "trans_mae_cm_nid": trans_n,
                "ms_total": sum(per.values()),
                **{f"ms_{k}": v for k, v in per.items()},
            },
        )
        rows.append(row)
    timing = {name: {"mean_ms": float(np.mean(v)), "n": len(v)} for name, v in stage_ms.items()}
    return {
        "experiment": "E3",
        "description": "Stage ablation + ms/frame. Neural timings are live on cache miss and reused from cache on replay; NID is always timed on CPU.",
        "n": len(raws),
        "device": str(runner.device),
        "timing_ms_per_stage": timing,
        "rows": rows,
        "expected_paths": EXPECTED_PATHS,
    }


def run_experiment(
    name: str,
    *,
    paths: ExperimentPaths | None = None,
    limit: int | None = None,
    val_limit: int | None = None,
    val_sequence: str = "07",
    accelerator: str = "auto",
    depth: str = PAPER_DEPTH,
    smoke: bool = False,
    force_forward: bool = False,
    out: str | Path | None = None,
    seed: int = 42,
    nid_cfg: NIDConfig | None = None,
) -> dict[str, Any]:
    """Entry used by ``scripts/run_icra2027.py``. ``name`` is E0/E1/E2/E3.

    Paper default is the full KITTI-C2L split and on-disk Depth-Anything.
    ``smoke=True`` (or ``--smoke``) caps at :data:`SMOKE_LIMIT` frames.
    """
    name = name.upper()
    paths = paths or ExperimentPaths.resolve()
    if smoke:
        limit = SMOKE_LIMIT if limit is None else limit
        val_limit = SMOKE_LIMIT if val_limit is None else val_limit
    runner = ExperimentRunner(
        paths,
        device=accelerator,
        depth=depth,
        nid_cfg=nid_cfg,
        force_forward=force_forward,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    test = runner.load_split("test", limit)

    if name == "E0":
        payload = run_e0(runner, test)
    elif name == "E1":
        payload = run_e1(runner, test, rng)
    elif name == "E2":
        val = runner.load_split("train", val_limit, sequences={val_sequence})
        payload = run_e2(runner, test, val)
    elif name == "E3":
        payload = run_e3(runner, test)
    else:
        raise ValueError(f"Unknown experiment {name!r}; expected E0, E1, E2, or E3.")

    if out is None:
        out = paths.cache_dir.parent / "icra2027" / name
    json_path, csv_path = write_results(out, payload)
    payload["written"] = {"json": str(json_path), "csv": str(csv_path)}
    return payload
