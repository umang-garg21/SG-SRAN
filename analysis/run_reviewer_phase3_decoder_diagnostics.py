#!/usr/bin/env python3
"""Run bounded decoder-start/dictionary-density diagnostics on paper checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from types import MethodType

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile, record_function

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.metric_panel_hardened import conjugated_ops  # noqa: E402
from analysis.reviewer_phase3_stable_angle import (  # noqa: E402
    symmetry_misorientation_degrees,
)
from analysis.prepare_cubochoric_stratified_dictionaries import (  # noqa: E402
    TABLES,
    sha256,
)
from analysis.verify_reviewer_phase3a_clearance import (  # noqa: E402
    verify_clearance,
    verify_plan_revision,
)
from models.SR_4x4_from_4x1_ocrp_anchorless import _normalize_quaternions  # noqa: E402
from inference.infer_iso_embedding_sr_attn import (  # noqa: E402
    _flatten_quat_chw,
    _load_model_from_checkpoint,
    _resolve_checkpoint,
)
from training.config_utils import load_and_prepare_config  # noqa: E402
from training.quaternion_dataset import QuaternionDataset  # noqa: E402
from utils.symmetry_utils import proper_symmetry_quaternions, resolve_symmetry  # noqa: E402


SAMPLE_IDS = tuple(range(10))
MAX_SECONDS = 45 * 60
STAGE_NAMES = (
    "pairwise_feature_distance",
    "topk_merge",
    "local_refinement",
    "decoder_diagnostic_total",
)
MATERIALS = (
    {
        "key": "fcc_in718",
        "crystal": "fcc",
        "symmetry": "O",
        "name": "IN718",
        "exp_dir": ROOT
        / "experiments/IN718/direct_reynolds_isometric_seed_runs/"
        "ocrp_direct_reynolds_isometric_l4_s42",
        "sample_dir": ROOT
        / "experiments/IN718/direct_reynolds_isometric_seed_runs/"
        "ocrp_direct_reynolds_isometric_l4_s42/inference/test_best/sr_quaternions",
    },
    {
        "key": "hcp_ti6al4v",
        "crystal": "hcp",
        "symmetry": "D6",
        "name": "Ti-6Al-4V",
        "exp_dir": ROOT
        / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/"
        "ocrp_direct_reynolds_isometric_l6_w5local_s42",
        "sample_dir": ROOT
        / "experiments/Ti64_DIC_Mclean_fresh_4x4_full_Train/ocrp_w5local_seed_runs/"
        "ocrp_direct_reynolds_isometric_l6_w5local_s42/inference/test_best/"
        "sr_quaternions",
    },
)


class BudgetExpired(RuntimeError):
    pass


def write_json(path: Path, data: dict[str, object]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def append_jsonl(path: Path, row: dict[str, object]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def condition_list(name: str) -> list[dict[str, object]]:
    return [
        {"key": "K1_full", "starts": 1, "fraction": 1.0, "row_count": int(TABLES[name]["rows"])},
        {"key": "K2_full", "starts": 2, "fraction": 1.0, "row_count": int(TABLES[name]["rows"])},
        {"key": "K4_full", "starts": 4, "fraction": 1.0, "row_count": int(TABLES[name]["rows"])},
        {"key": "K2_25", "starts": 2, "fraction": 0.25, "row_count": int(np.floor(int(TABLES[name]["rows"]) * 0.25))},
        {"key": "K2_50", "starts": 2, "fraction": 0.50, "row_count": int(np.floor(int(TABLES[name]["rows"]) * 0.50))},
    ]


def validate_runtime_table_record(
    record: dict[str, object], runtime_record: dict[str, object], crystal: str
) -> None:
    hash_fields = (
        ("quaternion_table_sha256", "quaternion_sha256"),
        ("feature_table_sha256", "feature_sha256"),
        ("metadata_sha256", "metadata_sha256"),
    )
    for manifest_key, runtime_key in hash_fields:
        if record.get(manifest_key) != runtime_record.get(runtime_key):
            raise AssertionError(
                f"Row archive {manifest_key} differs from runtime identity for {crystal}"
            )

    path_fields = (
        ("quaternion_path", "quaternion_path"),
        ("feature_path", "feature_path"),
        ("metadata_file", "metadata_path"),
    )
    for manifest_key, runtime_key in path_fields:
        if Path(str(record.get(manifest_key))).resolve() != Path(
            str(runtime_record.get(runtime_key))
        ).resolve():
            raise AssertionError(
                f"Row archive {manifest_key} differs from runtime identity for {crystal}"
            )


def load_validated_dictionary_rows(
    archive_path: Path, manifest_path: Path, identity_path: Path
) -> tuple[dict[str, np.ndarray], dict[str, object], str, dict[str, object], str]:
    archive_path = archive_path.resolve()
    manifest_path = manifest_path.resolve()
    identity_path = identity_path.resolve()
    row_manifest = json.loads(manifest_path.read_text())
    archive_sha256 = sha256(archive_path)
    if row_manifest.get("row_indices_file") != str(archive_path):
        raise AssertionError("Dictionary subset manifest points to a different row-index archive")
    if row_manifest.get("row_indices_sha256") != archive_sha256:
        raise AssertionError("Dictionary subset archive does not match its recorded SHA-256")
    if int(row_manifest.get("seed", -1)) != 42:
        raise AssertionError("Dictionary subset manifest does not use the frozen seed 42")
    if Path(str(row_manifest.get("runtime_identity_file", ""))).resolve() != identity_path:
        raise AssertionError("Dictionary row archive is tied to a different runtime identity file")
    identity_sha256 = sha256(identity_path)
    if row_manifest.get("runtime_identity_sha256") != identity_sha256:
        raise AssertionError("Runtime identity file changed after row-archive generation")
    runtime_identity = json.loads(identity_path.read_text())
    if runtime_identity.get("schema_version") != 1:
        raise AssertionError("Unsupported runtime identity schema")

    with np.load(archive_path, allow_pickle=False) as archive:
        rows = {name: np.asarray(archive[name]) for name in archive.files}

    for crystal, group in (("fcc", "O"), ("hcp", "D6")):
        table = TABLES[crystal]
        record = row_manifest.get("tables", {}).get(crystal, {})
        if (
            record.get("group") != group
            or int(record.get("table_rows", -1)) != int(table["rows"])
            or int(record.get("feature_dim", -1)) != int(table["features"])
            or record.get("nested") is not True
        ):
            raise AssertionError(f"Dictionary subset metadata is inconsistent for {crystal}")
        if record.get("requested_fractions") != [0.25, 0.5]:
            raise AssertionError(f"Unexpected dictionary fractions for {crystal}")
        matching_runtime = [
            value
            for value in runtime_identity.get("materials", {}).values()
            if value.get("crystal") == crystal
        ]
        if len(matching_runtime) != 1:
            raise AssertionError(f"Expected one runtime dictionary record for {crystal}")
        runtime_record = matching_runtime[0]
        validate_runtime_table_record(record, runtime_record, crystal)

        selected: dict[str, np.ndarray] = {}
        for label, fraction in (("25%", 0.25), ("50%", 0.5)):
            count = int(np.floor(int(table["rows"]) * fraction))
            key = f"{crystal}_{count}"
            if key not in rows:
                raise AssertionError(f"Missing dictionary subset {key}")
            indices = rows[key]
            if indices.dtype.kind not in "iu" or len(indices) != count:
                raise AssertionError(f"Invalid row-index dtype or count for {key}")
            if len(np.unique(indices)) != count:
                raise AssertionError(f"Duplicate rows in dictionary subset {key}")
            if int(indices.min()) < 0 or int(indices.max()) >= int(table["rows"]):
                raise AssertionError(f"Out-of-range row index in dictionary subset {key}")
            if int(record.get("selected_rows", {}).get(label, -1)) != count:
                raise AssertionError(f"Manifest row count differs for dictionary subset {key}")
            selected[label] = indices
        if not np.all(np.isin(selected["25%"], selected["50%"], assume_unique=True)):
            raise AssertionError(f"The 25% {crystal} rows are not nested in the 50% rows")

    return rows, row_manifest, archive_sha256, runtime_identity, identity_sha256


def expected_cache_paths(model: torch.nn.Module, cache_dir: Path) -> tuple[Path, Path, Path, dict[str, object]]:
    embedding = model.encoder.embedding
    target_irreps = str(model._decoder_kwargs["target_irreps"])
    target_dim = int(
        model.encoder.out_dim_a1 if target_irreps == "a1" else model.encoder.out_dim_full
    )
    metadata = {
        "cache_version": 2,
        "group_name": str(model.encoder.group_name),
        "d6_convention": str(getattr(embedding, "d6_convention", "na")),
        "embedding_mode": str(getattr(embedding, "embedding_mode", "tensor_product")),
        "max_harmonic_l": getattr(embedding, "max_harmonic_l", None),
        "metric_calibration": embedding.metric_calibration_metadata(),
        "target_irreps": target_irreps,
        "target_dim": target_dim,
        "irreps_a1": str(model.encoder.irreps_a1),
        "irreps_full": str(model.encoder.irreps_full),
        "cubochoric_resolution": int(model._decoder_kwargs["cubochoric_resolution"]),
        "method": str(model._decoder_kwargs["method"]),
        "max_table_rows": model._decoder_kwargs["max_table_rows"],
    }
    digest = hashlib.sha1(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    stem = f"{model.encoder.group_name.lower()}_full_cubochoric_r1_{digest}"
    return (
        cache_dir / f"{stem}_quats.npy",
        cache_dir / f"{stem}_feat.npy",
        cache_dir / f"{stem}_meta.json",
        metadata,
    )


def normalize_cache_root(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def check_budget(start: float, stage: str, max_seconds: int) -> None:
    elapsed = time.monotonic() - start
    if elapsed >= max_seconds:
        raise BudgetExpired(
            f"{max_seconds}-second in-run ceiling reached before {stage}; elapsed={elapsed:.1f}s"
        )


def timed_cuda_call(fn) -> tuple[object, float]:
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    result = fn()
    end_event.record()
    torch.cuda.synchronize()
    return result, float(start_event.elapsed_time(end_event))


def timed_cuda_and_wall_call(fn) -> tuple[object, float, float]:
    torch.cuda.synchronize()
    wall_start = time.perf_counter()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    result = fn()
    end_event.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    return result, float(start_event.elapsed_time(end_event)), wall_ms


def install_profiled_seed_search(decoder: torch.nn.Module):
    original = decoder._nearest_seed_indices

    def profiled(self, feat_target: torch.Tensor) -> torch.Tensor:
        k = min(self.num_starts, int(self.table_feat.shape[0]))
        n = int(feat_target.shape[0])
        t = int(self.table_feat.shape[0])
        q_chunk = int(self.seed_search_query_chunk_size)
        t_chunk = int(self.seed_search_table_chunk_size)
        out_idx: list[torch.Tensor] = []

        for q_start in range(0, n, q_chunk):
            q_end = min(q_start + q_chunk, n)
            q = feat_target[q_start:q_end]
            qb = int(q.shape[0])
            qn = (q * q).sum(dim=-1, keepdim=True)
            best_dist = torch.full((qb, k), float("inf"), device=q.device, dtype=q.dtype)
            best_idx = torch.zeros((qb, k), device=q.device, dtype=torch.long)

            for t_start in range(0, t, t_chunk):
                t_end = min(t_start + t_chunk, t)
                tf = self.table_feat[t_start:t_end]
                tfn = self.table_feat_norm[t_start:t_end]
                with record_function("pairwise_feature_distance"):
                    dist = qn + tfn.unsqueeze(0) - 2.0 * (q @ tf.T)

                with record_function("topk_merge"):
                    cand_k = min(k, int(dist.shape[1]))
                    d_chunk, i_chunk = torch.topk(dist, k=cand_k, largest=False, dim=1)
                    i_chunk = i_chunk + int(t_start)
                    if cand_k < k:
                        pad_d = torch.full(
                            (qb, k - cand_k), float("inf"), device=q.device, dtype=q.dtype
                        )
                        pad_i = torch.zeros(
                            (qb, k - cand_k), device=q.device, dtype=torch.long
                        )
                        d_chunk = torch.cat([d_chunk, pad_d], dim=1)
                        i_chunk = torch.cat([i_chunk, pad_i], dim=1)
                    merged_d = torch.cat([best_dist, d_chunk], dim=1)
                    merged_i = torch.cat([best_idx, i_chunk], dim=1)
                    keep = torch.topk(merged_d, k=k, largest=False, dim=1).indices
                    best_dist = torch.gather(merged_d, 1, keep)
                    best_idx = torch.gather(merged_i, 1, keep)
            out_idx.append(best_idx)
        return torch.cat(out_idx, dim=0)

    decoder._nearest_seed_indices = MethodType(profiled, decoder)
    return original


def install_profiled_decoder_forward(decoder: torch.nn.Module):
    original = decoder.forward

    def profiled(self, feat_target: torch.Tensor) -> torch.Tensor:
        feat_target = feat_target.detach().to(self.table_feat.device, dtype=torch.float32)
        bsz, cdim = feat_target.shape
        if cdim != self.target_dim:
            raise ValueError(
                f"Expected target dim {self.target_dim} for {self.target_irreps}, got {cdim}"
            )

        with torch.no_grad():
            idx = self._nearest_seed_indices(feat_target)
            q0 = self.table_quats[idx]

        if self.steps == 0:
            return _normalize_quaternions(q0[:, 0, :])

        k = q0.shape[1]
        u = torch.nn.Parameter(q0.clone())
        opt = torch.optim.Adam([u], lr=self.lr)
        with record_function("local_refinement"):
            for _ in range(self.steps):
                opt.zero_grad(set_to_none=True)
                q = _normalize_quaternions(u)
                q_flat = q.reshape(bsz * k, 4)
                feat_pred = self._encode_target_features(q_flat).reshape(bsz, k, cdim)
                loss_per = (feat_pred - feat_target.unsqueeze(1)).pow(2).mean(dim=-1)
                loss = loss_per.mean()
                loss.backward()
                opt.step()

            with torch.no_grad():
                q = _normalize_quaternions(u)
                q_flat = q.reshape(bsz * k, 4)
                feat_pred = self._encode_target_features(q_flat).reshape(bsz, k, cdim)
                loss_per = (feat_pred - feat_target.unsqueeze(1)).pow(2).mean(dim=-1)
                best_k = torch.argmin(loss_per, dim=1)
                batch_idx = torch.arange(bsz, device=feat_target.device)
                q_best = q[batch_idx, best_k]
        return _normalize_quaternions(q_best)

    decoder.forward = MethodType(profiled, decoder)
    return original


def select_spatial_sites(
    height: int,
    width: int,
    seed: int,
    grid_size: int = 32,
) -> np.ndarray:
    if height < grid_size or width < grid_size:
        raise ValueError(f"Map shape {(height, width)} is smaller than grid {grid_size}x{grid_size}")
    rng = np.random.default_rng(seed)
    sites = np.empty((grid_size * grid_size, 2), dtype=np.int32)
    index = 0
    for row in range(grid_size):
        y0, y1 = row * height // grid_size, (row + 1) * height // grid_size
        for col in range(grid_size):
            x0, x1 = col * width // grid_size, (col + 1) * width // grid_size
            sites[index] = (rng.integers(y0, y1), rng.integers(x0, x1))
            index += 1
    if np.unique(sites, axis=0).shape[0] != grid_size * grid_size:
        raise AssertionError("Spatial site selection produced duplicate coordinates")
    return sites


def end_to_end_once(model: torch.nn.Module, q_flat: torch.Tensor, lr_shape: tuple[int, int]) -> torch.Tensor:
    # Match inference: keep the outer pipeline in no_grad but enable the
    # decoder's internal gradient-based local optimization.
    with torch.no_grad():
        with torch.enable_grad():
            return model.forward_sr(q_flat, lr_shape=lr_shape, normalize_input=True)


def stage_profile(
    model: torch.nn.Module,
    features: list[torch.Tensor],
    condition: dict[str, object],
) -> dict[str, object]:
    rows = int(condition["row_count"])
    starts = int(condition["starts"])
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        with record_function("decoder_diagnostic_total"):
            for feat in features:
                with torch.enable_grad():
                    _ = model.decoder(feat)
    torch.cuda.synchronize()
    totals: dict[str, float] = {}
    for event in prof.key_averages():
        if event.key in STAGE_NAMES:
            totals[event.key] = float(event.cuda_time_total) / 1000.0
    if any(name not in totals or totals[name] <= 0 for name in STAGE_NAMES):
        raise RuntimeError(f"CUDA profiler did not return all named stage timings: {totals}")
    search_ms = totals["pairwise_feature_distance"] + totals["topk_merge"]
    return {
        "condition": condition["key"],
        "dictionary_rows": rows,
        "starts": starts,
        "query_count": int(sum(int(feat.shape[0]) for feat in features)),
        "pairwise_feature_distance_cuda_ms": totals["pairwise_feature_distance"],
        "topk_merge_cuda_ms": totals["topk_merge"],
        "local_refinement_cuda_ms": totals["local_refinement"],
        "seed_search_cuda_ms": search_ms,
        "decoder_total_cuda_ms": totals["decoder_diagnostic_total"],
        "decoder_unattributed_cuda_ms": max(
            0.0,
            totals["decoder_diagnostic_total"]
            - search_ms
            - totals["local_refinement"],
        ),
        "profiled_patches": len(features),
        "profile_repeats": 1,
        "timing_note": "CUDA profiler event totals for the declared profile scope; profiled instrumentation is not used for clean decoder timing repeats.",
    }


def load_fixed_test_patches(
    spec: dict[str, object],
    device: torch.device,
    runtime_table_identity: dict[str, object],
    sample_ids: tuple[int, ...] = SAMPLE_IDS,
) -> tuple[torch.nn.Module, object, Path, list[dict[str, object]]]:
    exp_dir = Path(spec["exp_dir"])
    sample_dir = Path(spec["sample_dir"])
    config_path = exp_dir / "config_new.json"
    cfg = load_and_prepare_config(config_path)
    checkpoint = _resolve_checkpoint(cfg, exp_dir, "best_model.pt")
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    model = _load_model_from_checkpoint(cfg, checkpoint, device=device).eval()
    if model.decoder is not None:
        raise AssertionError("Expected lazy decoder construction for cache isolation")
    if runtime_table_identity.get("material_key") != spec["key"]:
        raise AssertionError("Runtime table identity belongs to a different material")
    if sha256(checkpoint) != runtime_table_identity.get("checkpoint_sha256"):
        raise AssertionError("Final checkpoint changed since runtime identity capture")
    if sha256(config_path) != runtime_table_identity.get("config_sha256"):
        raise AssertionError("Final config changed since runtime identity capture")
    production_dir = normalize_cache_root(model._decoder_kwargs["table_cache_dir"])
    prod_q, prod_feat, prod_meta, expected_meta = expected_cache_paths(model, production_dir)
    if Path(str(runtime_table_identity.get("cache_dir"))).resolve() != production_dir:
        raise AssertionError("Runtime cache directory changed since identity capture")
    for path_key, current_path in (
        ("quaternion_path", prod_q),
        ("feature_path", prod_feat),
        ("metadata_path", prod_meta),
    ):
        if Path(str(runtime_table_identity.get(path_key))).resolve() != current_path.resolve():
            raise AssertionError(f"Runtime-selected {path_key} changed since identity capture")
    if expected_meta != runtime_table_identity.get("expected_metadata"):
        raise AssertionError("Runtime metadata changed since identity capture")
    if not all(path.is_file() for path in (prod_q, prod_feat, prod_meta)):
        raise FileNotFoundError("Runtime-selected production dictionary is incomplete")
    if json.loads(prod_meta.read_text()) != expected_meta:
        raise AssertionError(f"Production metadata differs from the current model: {prod_meta}")
    runtime_hashes = {
        "quaternion_sha256": sha256(prod_q),
        "feature_sha256": sha256(prod_feat),
        "metadata_sha256": sha256(prod_meta),
    }
    for name, digest in runtime_hashes.items():
        if digest != runtime_table_identity.get(name):
            raise AssertionError(f"Production {name} changed since runtime identity capture")

    dataset = QuaternionDataset(str(getattr(cfg, "dataset_root")), split="Test", preload=False)
    summary = json.loads((sample_dir.parent / "summary.json").read_text())
    summary_by_id = {int(row["sample_id"]): row for row in summary["records"]}
    if len(dataset) != len(summary_by_id):
        raise AssertionError(f"Unexpected held-out set size: dataset={len(dataset)} summary={len(summary_by_id)}")

    patches = []
    if not sample_ids or any(sample_id < 0 or sample_id >= len(dataset) for sample_id in sample_ids):
        raise ValueError(f"Invalid fixed sample ids: {sample_ids}")
    for sample_id in sample_ids:
        lr, hr = dataset.get_numpy_spatial_quat(sample_id)
        record = summary_by_id[sample_id]
        old_root = "Ti64_DIC_Mclean_fresh_4x4_existing_split"
        new_root = "Ti64_DIC_Mclean_fresh_4x4_full_Train"
        paths = {}
        for field in ("lr_npy", "hr_npy", "sr_npy"):
            path = Path(record[field])
            if not path.is_file() and old_root in str(path):
                path = Path(str(path).replace(old_root, new_root, 1))
            if not path.is_file():
                raise FileNotFoundError(path)
            paths[field] = path
        saved_lr = np.load(paths["lr_npy"], allow_pickle=False)
        saved_hr = np.load(paths["hr_npy"], allow_pickle=False)
        if not np.array_equal(saved_lr, lr) or not np.array_equal(saved_hr, hr):
            raise AssertionError(f"Saved inference inputs do not match Test loader at sample {sample_id}")
        lr_tensor = torch.from_numpy(quat_normalize(lr)).to(device=device, dtype=torch.float32)
        q_flat, lr_shape = _flatten_quat_chw(lr_tensor)
        with torch.no_grad():
            feat_lr = model.encode(q_flat)
            feat_hr, hr_shape = model._forward_sr_features(
                lr_quats=q_flat,
                feat_lr=feat_lr,
                lr_shape=lr_shape,
                return_aux=False,
            )
        if tuple(hr_shape) != tuple(hr.shape[:2]) or int(feat_hr.shape[0]) != hr.shape[0] * hr.shape[1]:
            raise AssertionError(f"Unexpected pre-decoder feature shape at sample {sample_id}: {feat_hr.shape}")
        site_seed = 42 + (0 if spec["crystal"] == "fcc" else 100_000) + sample_id
        sites = select_spatial_sites(hr.shape[0], hr.shape[1], site_seed)
        flat_sites = sites[:, 0] * hr.shape[1] + sites[:, 1]
        flat_site_tensor = torch.as_tensor(flat_sites, dtype=torch.long, device=feat_hr.device)
        saved_sr = np.load(paths["sr_npy"], allow_pickle=False)
        if saved_sr.shape != hr.shape:
            raise AssertionError(f"Saved SR shape differs from HR at sample {sample_id}: {saved_sr.shape}")
        key = dataset._parse_filename(Path(dataset.pairs[sample_id][1]).name)
        patches.append(
            {
                "sample_id": sample_id,
                "sample_key": key,
                "site_seed": site_seed,
                "sites": sites,
                "source_file_sha256": {
                    field: sha256(path) for field, path in paths.items()
                },
                "source_file_paths": {
                    field: str(path.resolve()) for field, path in paths.items()
                },
                "lr": lr,
                "hr": hr,
                "hr_sites": hr[sites[:, 0], sites[:, 1]],
                "saved_sr_sites": saved_sr[sites[:, 0], sites[:, 1]],
                "features": feat_hr.detach().to(torch.float32),
                "features_sites": feat_hr[flat_site_tensor].detach().to(torch.float32),
                "lr_tensor": lr_tensor,
                "lr_shape": lr_shape,
                "feature_shape": tuple(feat_hr.shape),
            }
        )
    return model, cfg, checkpoint, patches


def configure_dictionary(
    decoder: torch.nn.Module,
    full_quats: torch.Tensor,
    full_features: torch.Tensor,
    rows: np.ndarray | None,
    starts: int,
) -> None:
    decoder.num_starts = int(starts)
    if rows is None:
        decoder.table_quats = full_quats
        decoder.table_feat = full_features
    else:
        row_index = torch.as_tensor(rows, dtype=torch.long, device=full_features.device)
        decoder.table_quats = full_quats[row_index]
        decoder.table_feat = full_features[row_index]
    decoder.table_feat_norm = (decoder.table_feat * decoder.table_feat).sum(dim=-1)


def decode_once(model: torch.nn.Module, features: torch.Tensor) -> torch.Tensor:
    with torch.enable_grad():
        q = model.decoder(features)
    return model.reduce_to_fz(q)


def prediction_metrics(
    model: torch.nn.Module,
    pred: torch.Tensor,
    target_quats: np.ndarray,
    features: torch.Tensor,
    ops: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    target_shape = tuple(target_quats.shape[:-1])
    pred_np = quat_normalize(pred.detach().cpu().numpy().reshape(*target_shape, 4))
    angular = symmetry_misorientation_degrees(pred_np, target_quats, ops)
    with torch.no_grad():
        encoded = model.encode(pred.detach())
        residual = torch.linalg.vector_norm(encoded - features, dim=-1).detach().cpu().numpy()
    residual = np.asarray(residual, dtype=np.float32).reshape(target_shape)
    return pred_np, angular, residual


def describe_error(values: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_p68": float(np.percentile(values, 68)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
    }


def run_material(
    spec: dict[str, object],
    args: argparse.Namespace,
    run_start: float,
    manifest: dict[str, object],
    decoder_rows: dict[str, np.ndarray],
    row_table_metadata: dict[str, object],
    runtime_table_identity: dict[str, object],
) -> None:
    device = torch.device(f"cuda:{args.gpu}")
    key = str(spec["key"])
    stream_paths = {
        "saved_prediction_checks": args.out_dir / f"{key}_saved_prediction_checks.jsonl",
        "decoder_timing_rows": args.out_dir / f"{key}_decoder_timing_rows.jsonl",
        "metric_rows": args.out_dir / f"{key}_metric_rows.jsonl",
        "stage_profile_rows": args.out_dir / f"{key}_stage_profile_rows.jsonl",
        "encoder_timing_rows": args.out_dir / f"{key}_encoder_timing_rows.jsonl",
        "backbone_timing_rows": args.out_dir / f"{key}_backbone_timing_rows.jsonl",
        "end_to_end_timing_rows": args.out_dir / f"{key}_end_to_end_timing_rows.jsonl",
    }
    manifest["materials"][key] = {
        "status": "loading_inputs_and_features",
        "completed_conditions": [],
        "partial_streams": {name: str(path.relative_to(ROOT)) for name, path in stream_paths.items()},
    }
    write_json(args.out_dir / "run_state.json", manifest)
    model, cfg, checkpoint, patches = load_fixed_test_patches(
        spec,
        device,
        runtime_table_identity,
    )
    if runtime_table_identity.get("material_key") != key:
        raise AssertionError(f"Runtime table identity belongs to {runtime_table_identity.get('material_key')}, not {key}")
    if runtime_table_identity.get("crystal") != spec["crystal"] or runtime_table_identity.get("group") != spec["symmetry"]:
        raise AssertionError(f"Runtime material/symmetry identity changed for {key}")
    manifest["materials"][key] = {
        "status": "running",
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "completed_conditions": [],
        "partial_streams": {name: str(path.relative_to(ROOT)) for name, path in stream_paths.items()},
    }
    for path in stream_paths.values():
        with path.open("x", encoding="utf-8"):
            pass
    write_json(args.out_dir / "run_state.json", manifest)
    table_spec = TABLES[str(spec["crystal"])]
    production_dir = normalize_cache_root(model._decoder_kwargs["table_cache_dir"])
    prod_q, prod_feat, prod_meta, expected_meta = expected_cache_paths(model, production_dir)
    if Path(str(runtime_table_identity["cache_dir"])).resolve() != production_dir:
        raise AssertionError(f"Runtime cache directory changed since preflight for {key}: {production_dir}")
    for path_key, current_path in (
        ("quaternion_path", prod_q),
        ("feature_path", prod_feat),
        ("metadata_path", prod_meta),
    ):
        if Path(str(runtime_table_identity[path_key])).resolve() != current_path.resolve():
            raise AssertionError(f"Runtime-selected {path_key} changed since preflight for {key}")
    if expected_meta != runtime_table_identity.get("expected_metadata"):
        raise AssertionError(f"Runtime model metadata changed since preflight for {key}")
    if sha256(checkpoint) != runtime_table_identity.get("checkpoint_sha256"):
        raise AssertionError(f"Final checkpoint changed since runtime identity capture for {key}")
    if sha256(Path(str(runtime_table_identity["config_path"]))) != runtime_table_identity.get("config_sha256"):
        raise AssertionError(f"Final config changed since runtime identity capture for {key}")
    if not all(path.is_file() for path in (prod_q, prod_feat, prod_meta)):
        raise FileNotFoundError(f"Exact production cache is incomplete: {prod_q}, {prod_feat}, {prod_meta}")
    if json.loads(prod_meta.read_text()) != expected_meta:
        raise AssertionError(f"Cache metadata does not match checkpoint config: {prod_meta}")
    expected_shape = (int(table_spec["rows"]), int(table_spec["features"]))
    prod_feat_mmap = np.load(prod_feat, mmap_mode="r", allow_pickle=False)
    prod_q_mmap = np.load(prod_q, mmap_mode="r", allow_pickle=False)
    if prod_feat_mmap.shape != expected_shape or prod_q_mmap.shape != (expected_shape[0], 4):
        raise AssertionError(f"Unexpected production cache shapes: {prod_q_mmap.shape}, {prod_feat_mmap.shape}")
    prod_hashes_before = {
        "quaternion_sha256": sha256(prod_q),
        "feature_sha256": sha256(prod_feat),
        "metadata_sha256": sha256(prod_meta),
    }
    if (
        prod_hashes_before["quaternion_sha256"] != runtime_table_identity.get("quaternion_sha256")
        or prod_hashes_before["feature_sha256"] != runtime_table_identity.get("feature_sha256")
        or prod_hashes_before["metadata_sha256"] != runtime_table_identity.get("metadata_sha256")
    ):
        raise AssertionError(f"Runtime table hashes changed since preflight for {key}")
    if (
        prod_hashes_before["quaternion_sha256"]
        != row_table_metadata.get("quaternion_table_sha256")
        or prod_hashes_before["feature_sha256"]
        != row_table_metadata.get("feature_table_sha256")
    ):
        raise AssertionError(
            f"Production {key} table differs from the fixed-row-subset source: "
            f"cache_dir={production_dir}; quaternion_file={prod_q}; "
            f"quaternion_sha256={prod_hashes_before['quaternion_sha256']} "
            f"expected={row_table_metadata.get('quaternion_table_sha256')}; "
            f"feature_file={prod_feat}; "
            f"feature_sha256={prod_hashes_before['feature_sha256']} "
            f"expected={row_table_metadata.get('feature_table_sha256')}"
        )

    material_cache = args.temp_cache / key
    material_cache.mkdir(parents=True, exist_ok=False)
    model._decoder_kwargs["table_cache_dir"] = str(material_cache)
    torch.cuda.synchronize()
    build_started = time.perf_counter()
    decoder = model._build_decoder()
    torch.cuda.synchronize()
    build_ms = (time.perf_counter() - build_started) * 1000.0
    model.decoder = decoder
    fresh_q, fresh_feat, fresh_meta, fresh_metadata = expected_cache_paths(model, material_cache)
    if not all(path.is_file() for path in (fresh_q, fresh_feat, fresh_meta)):
        raise AssertionError("Fresh full dictionary build did not produce its cache files")
    if json.loads(fresh_meta.read_text()) != expected_meta:
        raise AssertionError("Fresh cache metadata differs from production metadata")
    if tuple(decoder.table_feat.shape) != expected_shape:
        raise AssertionError(f"Fresh dictionary has unexpected shape {decoder.table_feat.shape}")

    # Check the newly built table against the exact existing production cache.
    max_q_abs = 0.0
    max_feat_abs = 0.0
    compare_chunk = 131_072
    for start in range(0, expected_shape[0], compare_chunk):
        end = min(start + compare_chunk, expected_shape[0])
        q_ref = torch.from_numpy(np.asarray(prod_q_mmap[start:end])).to(device=device)
        f_ref = torch.from_numpy(np.asarray(prod_feat_mmap[start:end])).to(device=device)
        max_q_abs = max(max_q_abs, float(torch.max(torch.abs(q_ref - decoder.table_quats[start:end])).item()))
        max_feat_abs = max(max_feat_abs, float(torch.max(torch.abs(f_ref - decoder.table_feat[start:end])).item()))
    torch.cuda.synchronize()
    if max_q_abs > 2e-7 or max_feat_abs > 2e-6:
        raise AssertionError(f"Fresh table differs from production cache: q={max_q_abs}, feature={max_feat_abs}")

    # Three reloads from this fresh temporary cache; production caches stay read-only.
    reload_ms = []
    for reload_index in range(3):
        check_budget(run_start, f"{key} temporary table reload {reload_index + 1}", args.max_seconds)
        model.decoder = None
        del decoder
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        reload_started = time.perf_counter()
        decoder = model._build_decoder()
        torch.cuda.synchronize()
        reload_ms.append((time.perf_counter() - reload_started) * 1000.0)
        model.decoder = decoder

    temp_hashes = {
        "quaternion_sha256": sha256(fresh_q),
        "feature_sha256": sha256(fresh_feat),
        "metadata_sha256": sha256(fresh_meta),
    }
    model.decoder = None
    del decoder
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    model._decoder_kwargs["table_cache_dir"] = str(production_dir)
    decoder = model._build_decoder()
    torch.cuda.synchronize()
    model.decoder = decoder
    full_q = decoder.table_quats.detach()
    full_feat = decoder.table_feat.detach()
    if full_q.shape != (expected_shape[0], 4) or full_feat.shape != expected_shape:
        raise AssertionError("Loaded production dictionary has unexpected tensor shapes")
    if decoder.num_starts != 2 or decoder.steps != 60 or decoder.max_table_rows is not None:
        raise AssertionError(
            f"Checkpoint decoder settings differ from production: starts={decoder.num_starts}, "
            f"steps={decoder.steps}, max_rows={decoder.max_table_rows}"
        )
    if int(full_feat.shape[1]) != int(table_spec["features"]):
        raise AssertionError("Production feature dimension does not match cache metadata")
    manifest["materials"][key]["dictionary_build"] = {
        "production_cache_dir": str(production_dir),
        "production_cache_sha256": prod_hashes_before,
        "fresh_build_cache_dir": str(material_cache),
        "fresh_build_cache_sha256": temp_hashes,
        "fresh_build_wall_ms": build_ms,
        "three_warm_reload_wall_ms": reload_ms,
        "fresh_build_max_abs_diff_vs_production": {
            "quaternions": max_q_abs,
            "features": max_feat_abs,
        },
        "decoder_conditions_use": "exact production cache tables identified by runtime preflight",
    }
    write_json(args.out_dir / "run_state.json", manifest)

    # Verify production K=2/full-density output against the saved checkpoint predictions.
    ops = conjugated_ops(proper_symmetry_quaternions(resolve_symmetry(str(spec["symmetry"]))))
    saved_prediction_check = []
    for patch in patches:
        check_budget(run_start, f"{key} saved-prediction verification", args.max_seconds)
        configure_dictionary(decoder, full_q, full_feat, None, 2)
        pred = decode_once(model, patch["features_sites"])
        pred_np, _ang, _res = prediction_metrics(
            model, pred, patch["hr_sites"], patch["features_sites"], ops
        )
        comparison = symmetry_misorientation_degrees(
            pred_np, patch["saved_sr_sites"], ops
        )
        max_difference = float(np.max(comparison))
        if max_difference > 0.02:
            raise AssertionError(
                f"Saved production output differs by {max_difference:.6f} degrees "
                f"at a selected site for {key} sample {patch['sample_id']}"
            )
        saved_row = {
            "sample_id": patch["sample_id"],
            "sample_key": patch["sample_key"],
            "n_sites": int(comparison.size),
            "mean_deg": float(np.mean(comparison)),
            "p95_deg": float(np.percentile(comparison, 95)),
            "max_deg": max_difference,
        }
        saved_prediction_check.append(saved_row)
        append_jsonl(stream_paths["saved_prediction_checks"], saved_row)

    condition_results: dict[str, dict[int, dict[str, object]]] = {}
    decoder_timing_rows: list[dict[str, object]] = []
    stage_profile_rows: list[dict[str, object]] = []
    condition_parity_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    conditions = condition_list(str(spec["crystal"]))

    for condition in conditions:
        check_budget(run_start, f"{key} {condition['key']} warm-up", args.max_seconds)
        manifest["materials"][key]["current_condition"] = str(condition["key"])
        write_json(args.out_dir / "run_state.json", manifest)
        fraction = float(condition["fraction"])
        if fraction == 1.0:
            rows = None
        else:
            count = int(condition["row_count"])
            rows = decoder_rows[f"{spec['crystal']}_{count}"]
            if len(rows) != count or len(np.unique(rows)) != count:
                raise AssertionError(f"Invalid row selection for {key}/{condition['key']}")
        configure_dictionary(decoder, full_q, full_feat, rows, int(condition["starts"]))
        torch.cuda.synchronize()

        # One fixed-patch warm-up before the three synchronized timing repeats.
        _ = decode_once(model, patches[0]["features_sites"])
        torch.cuda.synchronize()

        cond_predictions: dict[int, dict[str, object]] = {}
        for repeat in range(1, 4):
            for patch in patches:
                check_budget(
                    run_start,
                    f"{key} {condition['key']} repeat {repeat} sample {patch['sample_id']}",
                    args.max_seconds,
                )
                pred, elapsed_ms = timed_cuda_call(
                    lambda p=patch: decode_once(model, p["features_sites"])
                )
                timing_row = {
                    "material": key,
                    "condition": condition["key"],
                    "repeat": repeat,
                    "sample_id": patch["sample_id"],
                    "sample_key": patch["sample_key"],
                    "dictionary_rows": condition["row_count"],
                    "density_fraction": fraction,
                    "starts": condition["starts"],
                    "steps": decoder.steps,
                    "n_queries": int(patch["features_sites"].shape[0]),
                    "synchronized_decoder_cuda_ms": elapsed_ms,
                }
                decoder_timing_rows.append(timing_row)
                append_jsonl(stream_paths["decoder_timing_rows"], timing_row)
                if repeat == 1:
                    pred_np, angular, residual = prediction_metrics(
                        model, pred, patch["hr_sites"], patch["features_sites"], ops
                    )
                    cond_predictions[int(patch["sample_id"])] = {
                        "prediction": pred_np,
                        "angular": angular,
                        "residual": residual,
                    }
                    metric_row: dict[str, object] = {
                        "material": key,
                        "sample_id": patch["sample_id"],
                        "sample_key": patch["sample_key"],
                        "condition": condition["key"],
                        "dictionary_rows": condition["row_count"],
                        "density_fraction": fraction,
                        "starts": condition["starts"],
                        "n_queries": int(angular.size),
                        "n_orientations": int(angular.size),
                    }
                    metric_row.update(describe_error(angular, "orientation_error_deg"))
                    metric_row.update(describe_error(residual, "feature_residual_l2"))
                    metric_rows.append(metric_row)
                    append_jsonl(stream_paths["metric_rows"], metric_row)

        condition_results[str(condition["key"])] = cond_predictions

        # Preserve a reference from the untouched decoder before instrumentation.
        probe = patches[0]["features_sites"][:32]
        reference = decode_once(model, probe)
        original_nearest = install_profiled_seed_search(decoder)
        original_forward = install_profiled_decoder_forward(decoder)
        try:
            instrumented = decode_once(model, probe)
            parity = symmetry_misorientation_degrees(
                reference.detach().cpu().numpy(),
                instrumented.detach().cpu().numpy(),
                ops,
            )
            parity_max = float(np.max(parity))
            if parity_max > 0.02:
                raise AssertionError(
                    f"Instrumented decoder differs by {parity_max:.6f} degrees "
                    f"for {key}/{condition['key']}"
                )
            parity_row = {
                "material": key,
                "condition": condition["key"],
                "n_probe_features": int(probe.shape[0]),
                "max_symmetry_aware_difference_deg": parity_max,
                "passed": True,
            }
            condition_parity_rows.append(parity_row)
            append_jsonl(stream_paths["stage_profile_rows"], {"record_type": "instrumented_parity", **parity_row})
            sampled_profile = {
                "material": key,
                "profile_scope": "sampled_sites_sample_0",
                **stage_profile(model, [patches[0]["features_sites"]], condition),
            }
            stage_profile_rows.append(sampled_profile)
            append_jsonl(stream_paths["stage_profile_rows"], sampled_profile)
            if condition["key"] == "K2_full":
                check_budget(
                    run_start, f"{key} full sample-0 stage profile", args.max_seconds
                )
                full_profile = {
                    "material": key,
                    "profile_scope": "full_patch_sample_0",
                    **stage_profile(model, [patches[0]["features"]], condition),
                }
                stage_profile_rows.append(full_profile)
                append_jsonl(stream_paths["stage_profile_rows"], full_profile)
        finally:
            decoder._nearest_seed_indices = original_nearest
            decoder.forward = original_forward

        print(
            f"{key}: completed {condition['key']} ({condition['row_count']} rows, "
            f"K={condition['starts']}) at {time.monotonic() - run_start:.1f}s",
            flush=True,
        )
        manifest["materials"][key]["completed_conditions"].append(str(condition["key"]))
        manifest["materials"][key]["decoder_timing_rows"] = decoder_timing_rows
        manifest["materials"][key]["stage_profile_rows"] = stage_profile_rows
        manifest["materials"][key]["instrumented_output_parity"] = condition_parity_rows
        manifest["materials"][key]["metric_rows"] = metric_rows
        manifest["materials"][key].pop("current_condition", None)
        write_json(args.out_dir / "run_state.json", manifest)

    baseline = condition_results["K2_full"]
    for row in metric_rows:
        sample_id = int(row["sample_id"])
        result = condition_results[str(row["condition"])][sample_id]
        base = baseline[sample_id]
        paired_error_delta = result["angular"] - base["angular"]
        paired_residual_delta = result["residual"] - base["residual"]
        row.update(describe_error(paired_error_delta, "paired_error_delta_deg"))
        row.update(describe_error(paired_residual_delta, "paired_feature_residual_delta_l2"))
    expected_conditions = {str(condition["key"]) for condition in conditions}
    if {row["condition"] for row in condition_parity_rows} != expected_conditions:
        raise AssertionError("Instrumented decoder parity did not pass every unique condition")

    # Profile encoder and feature-space backbone separately on the same ten inputs.
    encoder_rows: list[dict[str, object]] = []
    backbone_rows: list[dict[str, object]] = []
    for _ in range(3):
        for patch in patches:
            check_budget(run_start, f"{key} encoder/backbone stage timing", args.max_seconds)
            q_flat, lr_shape = _flatten_quat_chw(patch["lr_tensor"])
            feat_lr, enc_ms = timed_cuda_call(lambda q=q_flat: model.encode(q))
            _, backbone_ms = timed_cuda_call(
                lambda q=q_flat, f=feat_lr, shape=lr_shape: model._forward_sr_features(
                    lr_quats=q, feat_lr=f, lr_shape=shape, return_aux=False
                )
            )
            encoder_row = {"material": key, "sample_id": patch["sample_id"], "repeat": _ + 1, "encoder_cuda_ms": enc_ms}
            backbone_row = {"material": key, "sample_id": patch["sample_id"], "repeat": _ + 1, "feature_backbone_cuda_ms": backbone_ms}
            encoder_rows.append(encoder_row)
            backbone_rows.append(backbone_row)
            append_jsonl(stream_paths["encoder_timing_rows"], encoder_row)
            append_jsonl(stream_paths["backbone_timing_rows"], backbone_row)

    # Synchronized full-patch K=2/full-density latency on the fixed sample-0 case.
    configure_dictionary(decoder, full_q, full_feat, None, 2)
    end_to_end_rows: list[dict[str, object]] = []
    _ = end_to_end_once(
        model,
        _flatten_quat_chw(patches[0]["lr_tensor"])[0],
        patches[0]["lr_shape"],
    )
    torch.cuda.synchronize()
    patch = patches[0]
    q_flat, lr_shape = _flatten_quat_chw(patch["lr_tensor"])
    for repeat in range(1, 4):
        check_budget(
            run_start,
            f"{key} full-patch end-to-end repeat {repeat} sample 0",
            args.max_seconds,
        )
        _, elapsed_cuda_ms, elapsed_wall_ms = timed_cuda_and_wall_call(
            lambda q=q_flat, shape=lr_shape: end_to_end_once(model, q, shape)
        )
        end_to_end_row = {
            "material": key,
            "sample_id": patch["sample_id"],
            "sample_key": patch["sample_key"],
            "repeat": repeat,
            "decoder_starts": 2,
            "dictionary_rows": int(TABLES[str(spec["crystal"])] ["rows"]),
            "full_patch_height": int(patch["hr"].shape[0]),
            "full_patch_width": int(patch["hr"].shape[1]),
            "synchronized_end_to_end_cuda_ms": elapsed_cuda_ms,
            "synchronized_end_to_end_wall_ms": elapsed_wall_ms,
        }
        end_to_end_rows.append(end_to_end_row)
        append_jsonl(stream_paths["end_to_end_timing_rows"], end_to_end_row)

    # Hash the production cache again; the analysis must leave it untouched.
    prod_hashes_after = {
        "quaternion_sha256": sha256(prod_q),
        "feature_sha256": sha256(prod_feat),
        "metadata_sha256": sha256(prod_meta),
    }
    if prod_hashes_before != prod_hashes_after:
        raise AssertionError("An existing production dictionary cache changed during diagnostics")

    out_dir = args.out_dir / key
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_arrays = {
        f"sample_{p['sample_id']:02d}": p["features_sites"].detach().cpu().numpy()
        for p in patches
    }
    np.savez_compressed(out_dir / "sampled_predecoder_sr_features.npz", **feature_arrays)
    site_arrays = {
        f"sample_{p['sample_id']:02d}": p["sites"] for p in patches
    }
    np.savez_compressed(out_dir / "sampled_site_coordinates.npz", **site_arrays)
    prediction_arrays = {
        f"{cond}_sample_{sid:02d}": result["prediction"]
        for cond, result_map in condition_results.items()
        for sid, result in result_map.items()
    }
    np.savez_compressed(out_dir / "decoded_predictions.npz", **prediction_arrays)
    write_csv(out_dir / "per_patch_decoder_metrics.csv", metric_rows)
    write_csv(out_dir / "decoder_timing_repeats.csv", decoder_timing_rows)
    write_csv(out_dir / "decoder_stage_profile.csv", stage_profile_rows)
    write_csv(out_dir / "encoder_timing_repeats.csv", encoder_rows)
    write_csv(out_dir / "feature_backbone_timing_repeats.csv", backbone_rows)
    write_csv(out_dir / "end_to_end_timing_repeats.csv", end_to_end_rows)

    material_manifest = {
        "status": "completed",
        "name": spec["name"],
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_sha256": sha256(checkpoint),
        "config": str((Path(spec["exp_dir"]) / "config_new.json").relative_to(ROOT)),
        "config_sha256": sha256(Path(spec["exp_dir"]) / "config_new.json"),
        "dataset_root": str(getattr(cfg, "dataset_root")),
        "split": "Test",
        "sample_ids": list(SAMPLE_IDS),
        "sample_keys": [p["sample_key"] for p in patches],
        "sample_files_sha256": {
            str(p["sample_id"]): p["source_file_sha256"] for p in patches
        },
        "samples": len(patches),
        "hr_shape": list(patches[0]["hr"].shape),
        "predecoder_feature_shape_per_sample": list(patches[0]["feature_shape"]),
        "encoder_feature_dim": int(full_feat.shape[1]),
        "symmetry": spec["symmetry"],
        "decoder_production": {
            "starts": 2,
            "steps": decoder.steps,
            "lr": decoder.lr,
            "dictionary_rows": int(full_feat.shape[0]),
            "density": 1.0,
            "max_table_rows": decoder.max_table_rows,
            "metadata": expected_meta,
            "production_cache": str(prod_feat.relative_to(ROOT)),
            "production_cache_sha256_before_after_equal": prod_hashes_before == prod_hashes_after,
            "production_cache_hashes": prod_hashes_after,
            "fresh_build_cache": str(material_cache),
            "fresh_build_hashes": temp_hashes,
            "fresh_table_max_abs_diff_vs_production": {
                "quaternions": max_q_abs,
                "features": max_feat_abs,
            },
            "fresh_build_wall_ms": build_ms,
            "three_warm_reload_wall_ms": reload_ms,
        },
        "saved_prediction_reproduction": saved_prediction_check,
        "instrumented_output_parity": condition_parity_rows,
        "sampled_site_count_per_patch": int(patches[0]["sites"].shape[0]),
        "sampled_site_grid": "one seeded site per equal-area cell of a 32x32 grid",
        "sampled_site_seeds": {str(p["sample_id"]): p["site_seed"] for p in patches},
        "condition_metrics_use_sampled_sites_only": True,
        "conditions": conditions,
        "timing_repeats": 3,
        "warmups_per_decoder_condition": 1,
        "timing_cuda_synchronized": True,
        "timing_scope": "CUDA event time; encoder, feature backbone, decoder stages, and end-to-end reported separately.",
        "stage_profiles": stage_profile_rows,
        "output_dir": str(out_dir.relative_to(ROOT)),
    }
    manifest["materials"][key] = material_manifest
    write_json(out_dir / "manifest.json", material_manifest)
    write_json(args.out_dir / "run_state.json", manifest)
    del model
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "analysis/out/reviewer_phase3/decoder_diagnostics_20261216_attempt5",
    )
    parser.add_argument(
        "--temp-cache",
        type=Path,
        default=Path("/tmp/reviewer_phase3_decoder_cache_20261216_attempt5"),
    )
    parser.add_argument(
        "--row-archive",
        type=Path,
        default=ROOT / "analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.npz",
    )
    parser.add_argument(
        "--row-manifest",
        type=Path,
        default=ROOT / "analysis/out/reviewer_phase3/cubochoric_stratified_row_indices_20261216_attempt5.json",
    )
    parser.add_argument(
        "--runtime-identity",
        type=Path,
        default=ROOT / "analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5.json",
    )
    parser.add_argument(
        "--phase3a-receipt",
        type=Path,
        default=ROOT / "analysis/out/reviewer_phase3/runtime_dictionary_identity_cuda1_20261216_attempt5_receipt.json",
    )
    parser.add_argument(
        "--phase3a-review",
        type=Path,
        default=ROOT / "Paper/reviews/phase3/completion_review_03a_attempt5.md",
    )
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--gpu-uuid", type=str, default=None)
    parser.add_argument("--max-seconds", type=int, default=MAX_SECONDS)
    parser.add_argument("--pid-file", type=Path, default=None)
    return parser.parse_args()


def write_pid_marker(path: Path | None) -> None:
    if path is None:
        return
    path = path.resolve()
    with path.open("x", encoding="utf-8") as handle:
        json.dump({"pid": os.getpid(), "started_epoch_ns": time.time_ns()}, handle)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def main() -> None:
    args = parse_args()
    write_pid_marker(args.pid_file)
    if not 1 <= args.max_seconds <= MAX_SECONDS:
        raise ValueError(f"--max-seconds must be between 1 and {MAX_SECONDS}")
    if args.gpu_uuid is not None:
        if args.gpu != 0 or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
            raise RuntimeError(
                "A UUID-bound run requires CUDA logical device 0 and matching CUDA_VISIBLE_DEVICES"
            )
    plan_identity = verify_plan_revision(ROOT / "Paper/reviewer_revision_plan.md")
    args.out_dir = args.out_dir.resolve()
    args.temp_cache = args.temp_cache.resolve()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty output directory: {args.out_dir}")
    if args.temp_cache.exists():
        raise FileExistsError(f"Refusing to reuse temporary cache directory: {args.temp_cache}")
    phase3a_clearance = verify_clearance(
        args.runtime_identity,
        args.row_archive,
        args.row_manifest,
        args.phase3a_receipt,
        args.phase3a_review,
    )
    decoder_rows, row_manifest, row_archive_sha256, runtime_identity, runtime_identity_sha256 = (
        load_validated_dictionary_rows(args.row_archive, args.row_manifest, args.runtime_identity)
    )
    stratification_manifest = args.row_manifest.resolve()
    stratification_manifest_sha256 = sha256(stratification_manifest)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(args.gpu)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.temp_cache.mkdir(parents=True, exist_ok=False)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    run_start = time.monotonic()
    torch.cuda.synchronize()
    gpu_selector = args.gpu_uuid if args.gpu_uuid is not None else str(args.gpu)
    gpu_details = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu_selector,
            "--query-gpu=name,uuid,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if args.gpu_uuid is not None and args.gpu_uuid not in gpu_details:
        raise RuntimeError(
            f"CUDA logical device 0 was not bound to expected GPU UUID {args.gpu_uuid}: {gpu_details}"
        )
    manifest: dict[str, object] = {
        "status": "running",
        "plan_revision": plan_identity["revision"],
        "plan_sha256": plan_identity["sha256"],
        "phase": 3,
        "started_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "gpu": torch.cuda.get_device_name(args.gpu),
        "gpu_index": int(args.gpu),
        "gpu_uuid_expected": args.gpu_uuid,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_details_nvidia_smi": gpu_details,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "software_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "e3nn": package_version("e3nn"),
            "orix": package_version("orix"),
        },
        "gpu_cap_seconds": args.max_seconds,
        "sample_ids": list(SAMPLE_IDS),
        "sample_selection": "Fixed Test-loader indices 0-9; each uses the same 1,024 seeded HR-grid sites in every condition.",
        "source_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (
                Path(__file__).resolve(),
                ROOT / "models/SR_4x4_from_4x1_ocrp_anchorless.py",
                ROOT / "models/local_iso_embedding.py",
                ROOT / "analysis/metric_panel_hardened.py",
                ROOT / "analysis/audit_reviewer_phase3_runtime_dictionary_identity.py",
                ROOT / "analysis/verify_reviewer_phase3a_clearance.py",
                ROOT / "Paper/reviewer_revision_plan.md",
                ROOT / "analysis/mark_reviewer_phase3_wrapper_status.py",
                ROOT / "analysis/prepare_cubochoric_stratified_dictionaries.py",
                ROOT / "scripts/run_reviewer_phase3_dictionary_preflight.sh",
                ROOT / "scripts/launch_reviewer_phase3_dictionary_preflight_tmux.sh",
                ROOT / "scripts/run_reviewer_phase3_decoder_attempt12_in_tmux.sh",
                ROOT / "scripts/launch_reviewer_phase3_decoder_attempt12_tmux.sh",
                ROOT / "analysis/reviewer_phase3_stable_angle.py",
                ROOT / "analysis/reviewer_phase3_attempt_budget.py",
                ROOT / "analysis/reviewer_phase3_design_review_gate.py",
                ROOT / "tests/test_reviewer_phase3_decoder_stable_angles_attempt12.py",
                ROOT / "tests/test_reviewer_phase3_attempt_budget.py",
                ROOT / "tests/test_reviewer_phase3_design_review_gate.py",
                ROOT / "Paper/reviews/phase3/decoder_diagnostics_attempt12_design_rev4.md",
                ROOT / "Paper/reviews/phase3/design_review_decoder_diagnostics_attempt12_rev4.md",
                ROOT / "inference/infer_iso_embedding_sr_attn.py",
                ROOT / "training/quaternion_dataset.py",
                ROOT / "training/config_utils.py",
                ROOT / "utils/symmetry_utils.py",
            )
        },
        "python_process_pid": os.getpid(),
        "stratified_dictionary_manifest": str(stratification_manifest.relative_to(ROOT)),
        "stratified_dictionary_manifest_sha256": stratification_manifest_sha256,
        "runtime_dictionary_identity": str(args.runtime_identity.resolve()),
        "runtime_dictionary_identity_sha256": runtime_identity_sha256,
        "phase3a_independent_clearance": phase3a_clearance,
        "stratified_dictionary_archive": str(args.row_archive.resolve()),
        "stratified_dictionary_archive_sha256": row_archive_sha256,
        "stratified_dictionary_tables": row_manifest["tables"],
        "materials": {},
    }
    write_json(args.out_dir / "run_state.json", manifest)
    try:
        for spec in MATERIALS:
            check_budget(run_start, f"start {spec['key']}", args.max_seconds)
            manifest["current_material"] = spec["key"]
            write_json(args.out_dir / "run_state.json", manifest)
            run_material(
                spec,
                args,
                run_start,
                manifest,
                decoder_rows,
                row_manifest["tables"][str(spec["crystal"])],
                next(
                    value
                    for value in runtime_identity["materials"].values()
                    if value.get("crystal") == str(spec["crystal"])
                ),
            )
        manifest["status"] = "completed"
        manifest.pop("current_material", None)
    except BudgetExpired as exc:
        manifest["status"] = "stopped_at_gpu_work_cap"
        manifest["stop_reason"] = str(exc)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failure"] = f"{type(exc).__name__}: {exc}"
        write_json(args.out_dir / "run_state.json", manifest)
        raise
    finally:
        torch.cuda.synchronize()
        manifest["elapsed_wall_seconds"] = time.monotonic() - run_start
        manifest["elapsed_wall_minutes"] = manifest["elapsed_wall_seconds"] / 60.0
        write_json(args.out_dir / "run_state.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
