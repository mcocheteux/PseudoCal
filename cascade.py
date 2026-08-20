"""
End-to-end PseudoCal cascade evaluation.

Loads the trained stages (PseudoPillars → UniCal-M → UniCal-S, optional NID),
runs them in sequence on the test split starting from a large decalibration,
and reports the final calibration error (the same MAE/STD metrics UniCal uses).

Usage:
    python cascade.py data_dir=/path/to/kitti_raw \
        +ckpt.pseudopillars=logs/checkpoints/pseudopillars/last.ckpt \
        +ckpt.unical_m=logs/checkpoints/unical_m/last.ckpt \
        +ckpt.unical_s=logs/checkpoints/unical_s/last.ckpt \
        limit=200

    python cascade.py --config-name=cascade_icra2027 data_dir=/path/to/kitti_raw ...

Paper tables (KITTI-C2L, E0–E3, MacBook-safe): ``python scripts/run_icra2027.py E2``.
"""

from __future__ import annotations

import hydra
import pytorch_lightning as L
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from unical.utils.metrics import CalibMetrics

from pseudocal.cascade.cache import ForwardCache
from pseudocal.cascade.nid_refine import NIDConfig, NIDRefineStage
from pseudocal.cascade.runner import (
    CascadeCalibrator,
    PseudoPillarsStage,
    RawSample,
    UniCalRefineStage,
    resolve_device,
)

torch.set_float32_matmul_precision("high")


def _load_weights(
    model: L.LightningModule, ckpt: str | None, device: torch.device
) -> L.LightningModule:
    if ckpt:
        state = torch.load(ckpt, map_location="cpu")["state_dict"]
        # strict=False: PseudoPillars omits the frozen depth weights from its
        # checkpoint (they are reloaded from the pretrained source on construction).
        missing, unexpected = model.load_state_dict(state, strict=False)
        leaked = [k for k in unexpected if not k.startswith("depth.")]
        if leaked:
            raise RuntimeError(f"Unexpected checkpoint keys for {type(model).__name__}: {leaked}")
        del missing
    return model.to(device).eval()


def _nid_config(cfg: DictConfig) -> NIDConfig:
    nid = cfg.nid
    return NIDConfig(
        n_bins=int(nid.n_bins),
        image_feature=str(nid.image_feature),
        lidar_feature=str(nid.lidar_feature),
        method=str(nid.method),
        maxiter=int(nid.maxiter),
        rot_bound_deg=float(nid.rot_bound_deg),
        trans_bound_m=float(nid.trans_bound_m),
        min_depth=float(nid.min_depth),
        max_depth=float(nid.max_depth),
        max_points=int(nid.max_points),
        min_points=int(nid.min_points),
        seed=int(nid.seed),
    )


@hydra.main(config_path="configs", config_name="cascade", version_base="1.3")
def main(cfg: DictConfig) -> None:
    L.seed_everything(cfg.seed, workers=True)
    device = resolve_device(str(cfg.accelerator))

    # ── Stages (learned stages frozen) ────────────────────────────────
    pseudo_model = _load_weights(instantiate(cfg.pseudopillars), cfg.ckpt.pseudopillars, device)
    unical_m = _load_weights(instantiate(cfg.unical_m), cfg.ckpt.unical_m, device)
    unical_s = _load_weights(instantiate(cfg.unical_s), cfg.ckpt.unical_s, device)
    preprocessor = instantiate(cfg.preprocessor)

    for model in (pseudo_model, unical_m, unical_s):
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    stages = [
        PseudoPillarsStage(
            pseudo_model,
            width=cfg.dataset.width,
            height=cfg.dataset.height,
            edge_low=cfg.dataset.edge_low,
            edge_high=cfg.dataset.edge_high,
            edge_dilate=cfg.dataset.edge_dilate,
        ),
        UniCalRefineStage(unical_m, preprocessor, name="UniCal-M"),
        UniCalRefineStage(unical_s, preprocessor, name="UniCal-S"),
    ]
    if cfg.nid.enabled:
        stages.append(NIDRefineStage(_nid_config(cfg)))
    calibrator = CascadeCalibrator(stages, device=device)
    cache = ForwardCache(cfg.cache_dir) if cfg.get("cache_dir") else None

    # ── Raw test frames ───────────────────────────────────────────────
    dataset = instantiate(cfg.dataset)
    n = len(dataset) if cfg.limit is None else min(int(cfg.limit), len(dataset))
    raws = [RawSample(**dataset.raw_sample(i)) for i in range(n)]
    print(f"[cascade] evaluating {n} frames on {device} ({len(stages)} stages) …")

    metrics_acc = CalibMetrics()
    pipeline = "full+NID" if cfg.nid.enabled else "full"
    for i, raw in enumerate(raws):
        trace = calibrator.calibrate_traced(raw)
        metrics_acc.add(trace.T_final, raw.T_gt)
        if cache is not None:
            sid = raw.sample_id or f"kitti_{i:05d}"
            cache.save_forward(
                pipeline,
                sid,
                T_init=raw.T_init,
                T_gt=raw.T_gt,
                K=raw.K,
                T_after={rec.name: rec.T_after for rec in trace.stages},
                elapsed_ms=trace.elapsed_ms(),
            )
    metrics = metrics_acc.all_metrics()

    print("\n=== PseudoCal cascade — final calibration error ===")
    for key in ("rot/global/MAE", "rot/global/STD", "trans/global/MAE", "trans/global/STD"):
        if key in metrics:
            unit = "deg" if key.startswith("rot") else "cm"
            print(f"  {key:22s}: {metrics[key]:.4f} {unit}")
    print()
    for k in sorted(metrics):
        print(f"  {k:22s}: {metrics[k]:.4f}")


if __name__ == "__main__":
    main()
