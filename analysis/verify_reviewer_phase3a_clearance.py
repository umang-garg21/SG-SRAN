#!/usr/bin/env python3
"""Verify Phase 3A runtime evidence and its independent completion clearance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

REVIEWED_PLAN_REVISION = "2.19"
REVIEWED_PLAN_SHA256 = "ad3602d727ca65c7d876be7b356c47d51e15904b7e0a38477caf863d138104f3"
PHASE3A_PLAN_REVISION = "2.17"
PHASE3A_PLAN_SHA256 = "379fcd0408e77a25f04645991cbf4cdc7f338042223d2a34cc2e4b4ecab1eb76"
PHASE3A_PLAN_SNAPSHOT = (
    Path(__file__).resolve().parents[1]
    / "Paper/reviews/phase3/reviewer_revision_plan_rev2.17.md"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_plan_revision(
    plan_path: Path,
    expected_revision: str = REVIEWED_PLAN_REVISION,
    expected_sha256: str = REVIEWED_PLAN_SHA256,
) -> dict[str, str]:
    plan_path = plan_path.resolve()
    plan_text = plan_path.read_text(encoding="utf-8")
    revisions = re.findall(r"(?m)^\*\*Plan revision:\*\*\s+(\d+(?:\.\d+)+)\b", plan_text)
    if len(revisions) != 1 or revisions[0] != expected_revision:
        raise AssertionError(
            f"Reviewer plan revision must be exactly {expected_revision}; found {revisions}"
        )
    actual_sha256 = sha256(plan_path)
    if actual_sha256 != expected_sha256:
        raise AssertionError("Reviewer plan content does not match the design-reviewed SHA-256")
    return {"revision": revisions[0], "sha256": actual_sha256}


def verify_phase3a_plan_snapshot() -> dict[str, str]:
    return verify_plan_revision(
        PHASE3A_PLAN_SNAPSHOT,
        expected_revision=PHASE3A_PLAN_REVISION,
        expected_sha256=PHASE3A_PLAN_SHA256,
    )


def verify_clearance(
    identity_path: Path,
    archive_path: Path,
    manifest_path: Path,
    receipt_path: Path,
    review_path: Path,
) -> dict[str, object]:
    paths = {
        "identity": identity_path.resolve(),
        "row_archive": archive_path.resolve(),
        "row_manifest": manifest_path.resolve(),
    }
    receipt_path = receipt_path.resolve()
    review_path = review_path.resolve()
    for name, path in {**paths, "receipt": receipt_path, "review": review_path}.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing Phase 3A {name}: {path}")

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    plan_path = Path(__file__).resolve().parents[1] / "Paper/reviewer_revision_plan.md"
    plan_identity = verify_plan_revision(plan_path)
    phase3a_plan_identity = verify_phase3a_plan_snapshot()
    required_fields = {
        "session_start_epoch",
        "session_deadline_epoch",
        "session_start_epoch_ns",
        "session_deadline_epoch_ns",
        "receipt_written_epoch_ns",
        "timeout_smoke_exit_status",
        "timeout_smoke_child_pid",
        "timeout_smoke_child_gone",
        "timeout_smoke_child_cleanup_required",
        "python_timeout_seconds",
        "timeout_process_pid",
        "analysis_python_pid",
        "analysis_python_exit_status",
        "analysis_python_process_gone",
        "analysis_python_cleanup_required",
        "artifact_paths",
        "artifact_sha256",
        "plan_revision",
        "plan_sha256",
    }
    missing_fields = required_fields - receipt.keys()
    if missing_fields:
        raise AssertionError(f"Phase 3A receipt is missing required fields: {sorted(missing_fields)}")
    if receipt["plan_revision"] != phase3a_plan_identity["revision"]:
        raise AssertionError("Phase 3A receipt was created against a different reviewed plan revision")
    if receipt["plan_sha256"] != phase3a_plan_identity["sha256"]:
        raise AssertionError("Phase 3A receipt does not hash its preserved reviewed plan snapshot")

    for name in (
        "timeout_smoke_child_pid",
        "timeout_process_pid",
        "analysis_python_pid",
    ):
        value = receipt[name]
        if isinstance(value, bool) or not str(value).isdigit() or int(value) <= 0:
            raise AssertionError(f"Phase 3A receipt has invalid PID evidence: {name}")
    for name, expected in (
        ("timeout_smoke_child_gone", True),
        ("timeout_smoke_child_cleanup_required", False),
        ("analysis_python_process_gone", True),
        ("analysis_python_cleanup_required", False),
    ):
        if type(receipt[name]) is not bool or receipt[name] is not expected:
            raise AssertionError(f"Phase 3A receipt does not confirm {name}={expected}")
    if type(receipt["timeout_smoke_exit_status"]) is not int:
        raise AssertionError("Phase 3A timeout smoke exit status must be an integer")
    if receipt["analysis_python_exit_status"] != "0":
        raise AssertionError("Phase 3A identity/archive process did not exit successfully")
    if type(receipt["python_timeout_seconds"]) is not int:
        raise AssertionError("Phase 3A analysis timeout must be an integer")

    start = int(receipt["session_start_epoch"])
    deadline = int(receipt["session_deadline_epoch"])
    start_ns = int(receipt["session_start_epoch_ns"])
    deadline_ns = int(receipt["session_deadline_epoch_ns"])
    receipt_written_ns = int(receipt["receipt_written_epoch_ns"])
    receipt_mtime_ns = receipt_path.stat().st_mtime_ns
    if deadline_ns - start_ns != 120_000_000_000:
        raise AssertionError("Phase 3A receipt does not show the reviewed 120-second session cap")
    if start != start_ns // 1_000_000_000 or deadline != deadline_ns // 1_000_000_000:
        raise AssertionError("Phase 3A second-resolution and nanosecond timestamps disagree")
    if receipt["timeout_smoke_exit_status"] != 124:
        raise AssertionError("Phase 3A timeout smoke gate did not pass")
    if receipt_written_ns > deadline_ns or receipt_mtime_ns > deadline_ns:
        raise AssertionError("Phase 3A receipt was written after its 120-second deadline")
    if receipt_written_ns < start_ns or receipt_mtime_ns < start_ns:
        raise AssertionError("Phase 3A receipt timestamp precedes its session start")
    if not 1 <= receipt["python_timeout_seconds"] <= 100:
        raise AssertionError("Phase 3A analysis timeout exceeds its reviewed bound")

    expected_paths = receipt.get("artifact_paths", {})
    expected_hashes = receipt.get("artifact_sha256", {})
    actual_hashes: dict[str, str] = {}
    for name, path in paths.items():
        if Path(str(expected_paths.get(name, ""))).resolve() != path:
            raise AssertionError(f"Phase 3A receipt names a different {name} path")
        actual_hash = sha256(path)
        if expected_hashes.get(name) != actual_hash:
            raise AssertionError(f"Phase 3A {name} hash differs from the wrapper receipt")
        actual_hashes[name] = actual_hash

    identity = json.loads(paths["identity"].read_text(encoding="utf-8"))
    if identity.get("schema_version") != 1 or int(identity.get("gpu_index", -1)) != 1:
        raise AssertionError("Phase 3A identity is not the expected GPU-1 schema")
    if identity.get("plan_revision") != phase3a_plan_identity["revision"]:
        raise AssertionError("Runtime identity was captured against a different reviewed plan revision")
    if identity.get("plan_sha256") != phase3a_plan_identity["sha256"]:
        raise AssertionError("Runtime identity does not hash its preserved reviewed plan snapshot")
    row_manifest = json.loads(paths["row_manifest"].read_text(encoding="utf-8"))
    if Path(str(row_manifest.get("runtime_identity_file", ""))).resolve() != paths["identity"]:
        raise AssertionError("Row manifest refers to a different runtime identity file")
    if row_manifest.get("runtime_identity_sha256") != actual_hashes["identity"]:
        raise AssertionError("Row manifest does not hash the captured runtime identity")
    if Path(str(row_manifest.get("row_indices_file", ""))).resolve() != paths["row_archive"]:
        raise AssertionError("Row manifest refers to a different row archive")
    if row_manifest.get("row_indices_sha256") != actual_hashes["row_archive"]:
        raise AssertionError("Row manifest does not hash the row archive")

    review_mtime_ns = review_path.stat().st_mtime_ns
    if review_mtime_ns <= receipt_mtime_ns:
        raise AssertionError("Independent completion review predates the Phase 3A receipt")
    review = review_path.read_text(encoding="utf-8")
    review_without_code = re.sub(r"(?ms)^(```|~~~)[^\n]*\n.*?^\1\s*$", "", review)
    verdict_heads = list(
        re.finditer(
            r"(?im)^ {0,3}(#{1,6})\s*((?:(?:overall|final)\s+)?verdicts?)\b([^\n]*)$",
            review_without_code,
        )
    )
    canonical_head = (
        len(verdict_heads) == 1
        and verdict_heads[0].group(0) == "## Overall Verdict"
    )
    bold_verdict_heads = list(
        re.finditer(
            r"(?im)^\s*(?:[-*]\s*)?\*\*(?:(?:overall|final)\s+)?verdicts?\b[^*\n]*\*\*[^\n]*$",
            review_without_code,
        )
    )
    if not canonical_head or bold_verdict_heads:
        raise AssertionError("Completion review must contain only one canonical Overall Verdict section")
    verdict_tail = review_without_code[verdict_heads[0].end() :]
    verdict_lines = [line.strip() for line in verdict_tail.splitlines() if line.strip()]
    if not verdict_lines or verdict_lines[0] != "PASS":
        raise AssertionError("Independent Phase 3A Overall Verdict is not PASS")
    normalized_review = review_without_code.replace("**", "").replace("__", "")
    noncanonical_verdicts = re.findall(
        r"(?im)^\s*(?:[-*]\s*)?(?:(?:overall|final)\s+)?verdict\s*[:=]\s*(PASS|HOLD|FAIL)\b",
        normalized_review,
    )
    table_verdicts = []
    for line in review_without_code.splitlines():
        if "|" not in line:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        normalized_cells = [
            re.sub(r"\s+", " ", re.sub(r"[*_`~]", "", cell)).strip()
            for cell in cells
        ]
        verdict_cells = []
        has_same_cell_verdict = False
        for index, cell in enumerate(normalized_cells):
            same_cell = re.match(
                r"(?i)^(?:(?:overall|final)\s+)?verdict(?:\s*:\s*|\s+)(PASS|HOLD|FAIL)\b",
                cell,
            )
            if same_cell:
                has_same_cell_verdict = True
            if re.fullmatch(r"(?i)(?:(?:overall|final)\s+)?verdict\s*:?", cell):
                verdict_cells.append(index)
        if has_same_cell_verdict or any(
            re.search(r"(?i)\b(?:PASS|HOLD|FAIL)\b", later_cell)
            for index in verdict_cells
            for later_cell in normalized_cells[index + 1 :]
        ):
            table_verdicts.append(line)
    if noncanonical_verdicts or table_verdicts:
        raise AssertionError("Completion review contains a non-canonical or contradictory verdict declaration")
    if phase3a_plan_identity["sha256"] not in review:
        raise AssertionError("Completion review does not identify the exact Phase 3A plan snapshot hash")
    for name, digest in actual_hashes.items():
        if digest not in review or str(paths[name]) not in review:
            raise AssertionError(f"Completion review does not identify the exact {name} path and hash")

    return {
        "phase3a_receipt": str(receipt_path),
        "phase3a_receipt_sha256": sha256(receipt_path),
        "phase3a_review": str(review_path),
        "phase3a_review_sha256": sha256(review_path),
        "phase3a_artifact_sha256": actual_hashes,
        "phase3a_receipt_mtime_ns": receipt_mtime_ns,
        "phase3a_review_mtime_ns": review_mtime_ns,
        "phase3a_deadline_epoch_ns": deadline_ns,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify_clearance(
        args.identity,
        args.archive,
        args.manifest,
        args.receipt,
        args.review,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
