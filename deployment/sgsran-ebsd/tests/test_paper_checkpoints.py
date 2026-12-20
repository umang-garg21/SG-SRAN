from __future__ import annotations

from pathlib import Path

import pytest
import torch

from inference.infer_iso_embedding_sr_attn import _load_model_from_checkpoint
from sgsran_service.core import MATERIALS, _load_config

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECKPOINTS = {
    "FCC": REPO_ROOT
    / "experiments/IN718/direct_reynolds_isometric_seed_runs/ocrp_direct_reynolds_isometric_l4_s42_fresh_allepochs_20260707_2205/checkpoints/epoch_0012.pt",
    "HCP": REPO_ROOT
    / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/ocrp_direct_reynolds_isometric_l6_w5local_s42/checkpoints/best_model.pt",
}


@pytest.mark.parametrize("material", ["FCC", "HCP"])
def test_paper_checkpoint_strict_load(material: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint = CHECKPOINTS[material]
    if not checkpoint.is_file():
        pytest.skip("Original paper checkpoint is not present in this standalone checkout")
    monkeypatch.setenv("SGSRAN_CACHE_DIR", str(tmp_path / "decoder-cache"))
    config = _load_config(MATERIALS[material])
    model = _load_model_from_checkpoint(config, checkpoint, torch.device("cpu"))
    assert model.training is False

