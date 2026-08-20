#!/usr/bin/env python3
"""
ICRA 2027 BEV-to-Direct experiments (E0–E3). Frozen inference only — no training.

Laptop-safe defaults (8 frames). Skips with a clear error if KITTI-C2L /
checkpoints are missing. After a first run with checkpoints, the forward cache
lets a MacBook replay without re-forwarding.

Usage (from the repo root):

    python scripts/run_icra2027.py E0
    python scripts/run_icra2027.py E1 --limit 8
    python scripts/run_icra2027.py E2 --limit 8 --val-limit 8
    python scripts/run_icra2027.py E3 --accelerator mps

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
    p.add_argument("--limit", type=int, default=8, help="Max KITTI-C2L test frames (default 8).")
    p.add_argument(
        "--val-limit", type=int, default=8, help="Max val frames for E2 gate fit (seq 07)."
    )
    p.add_argument("--val-sequence", default="07", help="KITTI-C2L train sequence held out as val.")
    p.add_argument("--accelerator", default="auto", help="auto / cpu / mps / cuda")
    p.add_argument(
        "--depth",
        default="dummy",
        help="PseudoPillars depth backend when building the cache. dummy = no download.",
    )
    p.add_argument("--kitti-raw", default=None)
    p.add_argument("--kitti-c2l", default=None)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--cache-dir", default=None)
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
        print(
            f"  fusion-safe test pass rate: {gate.get('test_pass_rate')}  "
            f"(τ_nid={gate.get('tau_nid_vs_gt'):.4f}, τ_se3={gate.get('tau_se3'):.4f})"
        )
        print(f"  gate rule: {gate.get('rule')}")
    if "summary" in payload and isinstance(payload["summary"], dict):
        for key, val in payload["summary"].items():
            print(f"  summary[{key}]: {val}")
    print(f"  wrote {written.get('json')}  {written.get('csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
