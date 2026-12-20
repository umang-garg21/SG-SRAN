from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint
from sgsran_service.core import MATERIALS, _load_config

HANDOFF_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = {
    "FCC": HANDOFF_ROOT / "checkpoints/fcc_epoch_0012.pt",
    "HCP": HANDOFF_ROOT / "checkpoints/hcp_best_model.pt",
}


@pytest.mark.parametrize("material", ["FCC", "HCP"])
def test_paper_checkpoint_strict_load(material: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = CHECKPOINTS[material]
    if not checkpoint.is_file():
        pytest.skip("Packaged paper checkpoint is missing from the handoff")
    monkeypatch.setenv("SGSRAN_CACHE_DIR", str(tmp_path / "decoder-cache"))
    config = _load_config(MATERIALS[material])
    model = _load_model_from_checkpoint(config, checkpoint, torch.device("cpu"))
    assert model.training is False
