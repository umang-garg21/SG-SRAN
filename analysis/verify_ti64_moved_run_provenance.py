#!/usr/bin/env python3
"""Check saved Ti-6Al-4V test arrays after the experiment directory was moved."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.quaternion_dataset import QuaternionDataset


OLD_ROOT = "Ti64_DIC_Mclean_fresh_4x4_existing_split"
NEW_ROOT = "Ti64_DIC_Mclean_fresh_4x4_full_Train"
RUN_NAME = "ocrp_direct_reynolds_isometric_l6_w5local_4x4_fresh_ti64_dic_mclean"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/data/home/umang/Materials/Materials_data_mount/datasets/Ti64_DIC_Mclean_QSR_x4"),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "experiments" / NEW_ROOT / RUN_NAME,
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    summary_path = run_dir / "inference" / "test_best" / "summary.json"
    summary = json.loads(summary_path.read_text())
    records = summary["records"]
    if len(records) != 72:
        raise AssertionError(f"Expected 72 test records, found {len(records)}")

    referenced_paths = []
    resolved_paths = []
    for record in records:
        if record["sample_id"] != len(referenced_paths) // 3:
            raise AssertionError("Summary sample IDs are not in loader order")
        for key in ("sr_npy", "lr_npy", "hr_npy"):
            old_path = Path(record[key])
            if OLD_ROOT not in str(old_path):
                raise AssertionError(f"Unexpected run root in {key}: {old_path}")
            new_path = Path(str(old_path).replace(OLD_ROOT, NEW_ROOT, 1))
            if not new_path.is_file():
                raise FileNotFoundError(new_path)
            referenced_paths.append(str(old_path))
            resolved_paths.append(str(new_path))

    dataset = QuaternionDataset(str(args.dataset_root), split="Test", preload=False)
    if len(dataset) != len(records):
        raise AssertionError(f"Dataset has {len(dataset)} pairs; summary has {len(records)}")

    exact_hr = 0
    exact_lr = 0
    max_hr_abs = 0.0
    max_lr_abs = 0.0
    for index, record in enumerate(records):
        saved_hr = np.load(resolved_paths[index * 3 + 2], allow_pickle=False)
        saved_lr = np.load(resolved_paths[index * 3 + 1], allow_pickle=False)
        loader_lr, loader_hr = dataset.get_numpy_spatial_quat(index)
        hr_match = saved_hr.shape == loader_hr.shape and np.array_equal(saved_hr, loader_hr)
        lr_match = saved_lr.shape == loader_lr.shape and np.array_equal(saved_lr, loader_lr)
        exact_hr += int(hr_match)
        exact_lr += int(lr_match)
        if saved_hr.shape == loader_hr.shape:
            max_hr_abs = max(max_hr_abs, float(np.max(np.abs(saved_hr - loader_hr))))
        if saved_lr.shape == loader_lr.shape:
            max_lr_abs = max(max_lr_abs, float(np.max(np.abs(saved_lr - loader_lr))))

    result = {
        "summary": str(summary_path),
        "records": len(records),
        "saved_array_paths": len(referenced_paths),
        "paths_resolved_by_single_root_substitution": len(resolved_paths),
        "missing_rebased_paths": 0,
        "dataset_loader_pairs": len(dataset),
        "exact_hr_matches": exact_hr,
        "exact_lr_matches": exact_lr,
        "max_hr_absolute_difference": max_hr_abs,
        "max_lr_absolute_difference": max_lr_abs,
        "checkpoint_present_at_moved_run_path": (run_dir / "checkpoints" / "best_model.pt").is_file(),
        "train_completion_marker_present": (run_dir / "logs" / "train.done").is_file(),
        "inference_completion_marker_present": (run_dir / "logs" / "infer_test_best.done").is_file(),
        "training_log_records_completion": "Training complete." in (run_dir / "logs" / "tmux_train.log").read_text(errors="replace"),
        "inference_log_records_72_outputs": "Samples written: 72" in (run_dir / "logs" / "tmux_infer_test_best.log").read_text(errors="replace"),
        "saved_run_files_rewritten": False,
        "checkpoint_output_cryptographic_link_verified": False,
    }
    if exact_hr != 72 or exact_lr != 72:
        raise AssertionError(f"Saved arrays did not exactly match loader data: {result}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
