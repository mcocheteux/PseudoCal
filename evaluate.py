"""
Standalone single-stage evaluation on the test split.

Usage:
    python evaluate.py data_dir=/path/to/kitti_raw model=pseudopillars data=kitti_pillars \
        +ckpt=logs/checkpoints/pseudopillars/last.ckpt

For end-to-end cascade metrics, use ``cascade.py``. For the ICRA 2027
BEV-to-Direct paper tables (E0–E3 on KITTI-C2L, including the NID refine and
E2 extra columns), use ``python scripts/run_icra2027.py E2``.
"""

from __future__ import annotations

import hydra
import pytorch_lightning as L
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig

torch.set_float32_matmul_precision("high")


@hydra.main(config_path="configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    ckpt: str = cfg.get("ckpt", None)
    assert ckpt, "Provide a checkpoint path: +ckpt=/path/to/model.ckpt"

    L.seed_everything(cfg.seed, workers=True)

    datamodule = instantiate(cfg.data)
    model = instantiate(cfg.model)

    trainer = L.Trainer(
        accelerator=cfg.trainer.accelerator,
        devices=1,
        logger=False,
    )
    trainer.test(model, datamodule=datamodule, ckpt_path=ckpt)


if __name__ == "__main__":
    main()
