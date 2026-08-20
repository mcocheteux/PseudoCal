#!/usr/bin/env python3
"""
ICRA 2027 BEV-to-Direct experiments (E0–E3). Frozen inference only — no training.

Paper default: full KITTI-C2L split + on-disk Depth-Anything snapshot
(not dummy — dummy PseudoPillars is not ±180° capture and poisons E1).
8-frame runs are smoke only (``--smoke``).

Skips with a clear error if KITTI-C2L / stage checkpoints / depth snapshot
are missing. After a first run with those present, the forward cache lets a
MacBook replay without re-forwarding.

Usage (from the repo root):

    python scripts/run_icra2027.py E0
    python scripts/run_icra2027.py E1
    python scripts/run_icra2027.py E2
    python scripts/run_icra2027.py E3 --accelerator mps
    python scripts/run_icra2027.py E0 --smoke          # 8 frames only

Expected local paths: see ``pseudocal.cascade.local_data.EXPECTED_PATHS``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/run_icra2027.py` without an editable install.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("experiment", choices=["E0", "E1", "E2", "E3", "e0", "e1", "e2", "e3"])
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Cap at 8 test/val frames. Paper default is the full split.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max KITTI-C2L test frames (default: all; --smoke uses 8).",
    )
    p.add_argument(
        "--val-limit",
        type=int,
        default=None,
        help="Max val frames for E2 gate fit (default: all of seq 07; --smoke uses 8).",
    )
    p.add_argument("--val-sequence", default="07", help="KITTI-C2L train sequence held out as val.")
    p.add_argument("--accelerator", default="auto", help="auto / cpu / mps / cuda")
    p.add_argument(
        "--depth",
        default="depth_anything",
        help="PseudoPillars depth backend. Paper/default is on-disk Depth-Anything "
        "(logs/checkpoints/depth_anything or $PSEUDOCAL_DEPTH_CKPT). dummy is not "
        "the paper path and must not fill the E1 cache.",
    )
    p.add_argument("--kitti-raw", default=None)
    p.add_argument("--kitti-c2l", default=None)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--depth-ckpt", default=None, help="Local Depth-Anything snapshot directory.")
    p.add_argument("--out", default=None, help="Output stem (writes .json and .csv).")
    p.add_argument("--force-forward", action="store_true", help="Ignore the forward cache.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nid-maxiter", type=int, default=80)
    return p.parse_args()


def main() -> int:
    args = _parse()
    from pseudocal.cascade.experiments import ExperimentPaths, run_experiment
    from pseudocal.cascade.local_data import MissingLocalDataError
    from pseudocal.cascade.nid_refine import NIDConfig

    paths = ExperimentPaths.resolve(
        kitti_raw=args.kitti_raw,
        kitti_c2l=args.kitti_c2l,
        ckpt_dir=args.ckpt_dir,
        cache_dir=args.cache_dir,
        depth_ckpt=args.depth_ckpt,
    )
    try:
        payload = run_experiment(
            args.experiment,
            paths=paths,
            limit=args.limit,
            val_limit=args.val_limit,
            val_sequence=args.val_sequence,
            accelerator=args.accelerator,
            depth=args.depth,
            smoke=args.smoke,
            force_forward=args.force_forward,
            out=args.out,
            seed=args.seed,
            nid_cfg=NIDConfig(maxiter=args.nid_maxiter),
        )
    except MissingLocalDataError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    written = payload.get("written", {})
    print(
        f"[{payload['experiment']}] n={payload.get('n') or payload.get('n_test')}  device={payload.get('device')}"
    )
    if "gate" in payload:
        gate = payload["gate"]
        tau = gate.get("tau_nid_photometric")
        print(
            f"  fusion-safe test pass rate: {gate.get('test_pass_rate')}  "
            f"(τ_nid_photometric={tau}, τ_se3={gate.get('tau_se3')})"
        )
        print(f"  gate rule: {gate.get('rule')}")
    if "summary" in payload and isinstance(payload["summary"], dict):
        for key, val in payload["summary"].items():
            print(f"  summary[{key}]: {val}")
    print(f"  wrote {written.get('json')}  {written.get('csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
