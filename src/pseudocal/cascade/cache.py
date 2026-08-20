"""
Disk cache for frozen cascade forwards (and E2 extra columns).

Learned stages are expensive and their checkpoints/weights may live only on the
MacBook. Given KITTI-C2L sample ids, we store the 4×4 ``T`` after each stage so
E0–E3 can replay without re-downloading or re-forwarding. NID is cheap and is
re-run on CPU; its E2 extra columns are cached next to the pose so a second
pass does not re-project either.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from unical.utils.transform import Transform


def _safe(sample_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in sample_id)


def _as_T(matrix: np.ndarray) -> Transform:
    return Transform(np.asarray(matrix, dtype=np.float32).reshape(4, 4))


class ForwardCache:
    """Per-frame ``.npz`` cache keyed by ``(pipeline, sample_id)``."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def forward_path(self, pipeline: str, sample_id: str) -> Path:
        return self.root / "forwards" / pipeline / f"{_safe(sample_id)}.npz"

    def e2_path(self, e2_init: str, sample_id: str) -> Path:
        return self.root / "e2" / e2_init / f"{_safe(sample_id)}.npz"

    def gate_path(self) -> Path:
        return self.root / "e2" / "gate_thresholds.json"

    def has_forward(self, pipeline: str, sample_id: str) -> bool:
        return self.forward_path(pipeline, sample_id).exists()

    def has_e2(self, e2_init: str, sample_id: str) -> bool:
        return self.e2_path(e2_init, sample_id).exists()

    def save_forward(
        self,
        pipeline: str,
        sample_id: str,
        *,
        T_init: Transform,
        T_gt: Transform,
        K: np.ndarray,
        T_after: dict[str, Transform],
        elapsed_ms: dict[str, float] | None = None,
    ) -> Path:
        path = self.forward_path(pipeline, sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "sample_id": np.asarray(sample_id),
            "pipeline": np.asarray(pipeline),
            "T_init": np.asarray(T_init.matrix, dtype=np.float32),
            "T_gt": np.asarray(T_gt.matrix, dtype=np.float32),
            "K": np.asarray(K, dtype=np.float32),
            "stage_names": np.asarray(list(T_after.keys())),
        }
        for name, T in T_after.items():
            payload[f"T_after_{name}"] = np.asarray(T.matrix, dtype=np.float32)
        if elapsed_ms:
            payload["elapsed_names"] = np.asarray(list(elapsed_ms.keys()))
            payload["elapsed_ms"] = np.asarray(
                [elapsed_ms[k] for k in elapsed_ms], dtype=np.float64
            )
        np.savez_compressed(path, **payload)
        return path

    def load_forward(self, pipeline: str, sample_id: str) -> dict:
        path = self.forward_path(pipeline, sample_id)
        if not path.exists():
            raise FileNotFoundError(path)
        data = np.load(path, allow_pickle=False)
        names = [str(n) for n in data["stage_names"].tolist()]
        T_after = {n: _as_T(data[f"T_after_{n}"]) for n in names}
        elapsed: dict[str, float] = {}
        if "elapsed_names" in data.files:
            keys = [str(n) for n in data["elapsed_names"].tolist()]
            vals = data["elapsed_ms"].tolist()
            elapsed = {k: float(v) for k, v in zip(keys, vals, strict=True)}
        return {
            "sample_id": str(data["sample_id"]),
            "pipeline": str(data["pipeline"]),
            "T_init": _as_T(data["T_init"]),
            "T_gt": _as_T(data["T_gt"]),
            "K": np.asarray(data["K"], dtype=np.float32),
            "T_after": T_after,
            "elapsed_ms": elapsed,
        }

    def save_e2(
        self,
        e2_init: str,
        sample_id: str,
        *,
        T_cascade: Transform,
        T_nid: Transform,
        columns: dict[str, float],
    ) -> Path:
        path = self.e2_path(e2_init, sample_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, object] = {
            "sample_id": np.asarray(sample_id),
            "e2_init": np.asarray(e2_init),
            "T_cascade": np.asarray(T_cascade.matrix, dtype=np.float32),
            "T_nid": np.asarray(T_nid.matrix, dtype=np.float32),
        }
        for key, value in columns.items():
            payload[key] = np.asarray(value, dtype=np.float64)
        np.savez_compressed(path, **payload)
        return path

    def load_e2(self, e2_init: str, sample_id: str) -> dict:
        path = self.e2_path(e2_init, sample_id)
        if not path.exists():
            raise FileNotFoundError(path)
        data = np.load(path, allow_pickle=False)
        skip = {"sample_id", "e2_init", "T_cascade", "T_nid"}
        columns = {k: float(data[k]) for k in data.files if k not in skip}
        return {
            "sample_id": str(data["sample_id"]),
            "e2_init": str(data["e2_init"]),
            "T_cascade": _as_T(data["T_cascade"]),
            "T_nid": _as_T(data["T_nid"]),
            "columns": columns,
        }

    def save_gate(self, payload: dict) -> Path:
        path = self.gate_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        return path

    def load_gate(self) -> dict | None:
        path = self.gate_path()
        if not path.exists():
            return None
        return json.loads(path.read_text())
