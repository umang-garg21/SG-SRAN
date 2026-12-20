import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from analysis.verify_reviewer_phase3a_clearance import (
    verify_clearance,
    verify_phase3a_plan_snapshot,
    verify_plan_revision,
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _set_mtime_ns(path, value):
    os.utime(path, ns=(value, value))


def _phase3a_files(tmp_path):
    plan_identity = verify_phase3a_plan_snapshot()
    identity = _write_json(
        tmp_path / "identity.json",
        {
            "schema_version": 1,
            "gpu_index": 1,
            "plan_revision": plan_identity["revision"],
            "plan_sha256": plan_identity["sha256"],
        },
    )
    archive = tmp_path / "rows.npz"
    archive.write_bytes(b"row archive fixture")
    manifest = _write_json(
        tmp_path / "rows.json",
        {
            "runtime_identity_file": str(identity.resolve()),
            "runtime_identity_sha256": _sha(identity),
            "row_indices_file": str(archive.resolve()),
            "row_indices_sha256": _sha(archive),
        },
    )
    start_ns = time.time_ns() - 60_000_000_000
    deadline_ns = start_ns + 120_000_000_000
    start = start_ns // 1_000_000_000
    deadline = deadline_ns // 1_000_000_000
    receipt_time_ns = start_ns + 1_000_000_000
    receipt = _write_json(
        tmp_path / "receipt.json",
        {
            "session_start_epoch": start,
            "session_deadline_epoch": deadline,
            "session_start_epoch_ns": start_ns,
            "session_deadline_epoch_ns": deadline_ns,
            "receipt_written_epoch_ns": receipt_time_ns,
            "plan_revision": plan_identity["revision"],
            "plan_sha256": plan_identity["sha256"],
            "python_timeout_seconds": 90,
            "timeout_smoke_exit_status": 124,
            "timeout_smoke_child_pid": "12345",
            "timeout_smoke_child_gone": True,
            "timeout_smoke_child_cleanup_required": False,
            "timeout_process_pid": "12346",
            "analysis_python_pid": "12347",
            "analysis_python_exit_status": "0",
            "analysis_python_process_gone": True,
            "analysis_python_cleanup_required": False,
            "artifact_paths": {
                "identity": str(identity.resolve()),
                "row_archive": str(archive.resolve()),
                "row_manifest": str(manifest.resolve()),
            },
            "artifact_sha256": {
                "identity": _sha(identity),
                "row_archive": _sha(archive),
                "row_manifest": _sha(manifest),
            },
        },
    )
    review = tmp_path / "completion_review.md"
    review.write_text(
        "# Phase 3A completion review\n\n"
        "## Overall Verdict\nPASS\n\n"
        f"Plan SHA-256: `{plan_identity['sha256']}`\n\n"
        "## Artifact identity\n"
        + "\n".join(
            f"- `{path.resolve()}`: `{_sha(path)}`"
            for path in (identity, archive, manifest)
        )
        + "\n",
        encoding="utf-8",
    )
    _set_mtime_ns(identity, start_ns + 10)
    _set_mtime_ns(archive, start_ns + 20)
    _set_mtime_ns(manifest, start_ns + 30)
    _set_mtime_ns(receipt, receipt_time_ns)
    _set_mtime_ns(review, receipt_time_ns + 1_000_000_000)
    return identity, archive, manifest, receipt, review


def test_phase3a_clearance_accepts_matching_successful_evidence(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)

    result = verify_clearance(identity, archive, manifest, receipt, review)

    assert result["phase3a_artifact_sha256"]["identity"] == _sha(identity)
    assert result["phase3a_artifact_sha256"]["row_archive"] == _sha(archive)


def test_phase3a_clearance_rejects_changed_archive(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    archive.write_bytes(b"changed row archive")

    with pytest.raises(AssertionError, match="row_archive hash"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_keeps_receipt_bound_to_original_plan_snapshot(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    current_plan = verify_plan_revision(
        Path(__file__).resolve().parents[1] / "Paper/reviewer_revision_plan.md"
    )
    payload["plan_revision"] = current_plan["revision"]
    payload["plan_sha256"] = current_plan["sha256"]
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    _set_mtime_ns(receipt, payload["receipt_written_epoch_ns"])
    _set_mtime_ns(review, payload["receipt_written_epoch_ns"] + 1_000_000_000)

    with pytest.raises(AssertionError, match="different reviewed plan revision"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_rejects_failed_preflight(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["analysis_python_exit_status"] = "1"
    receipt.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(AssertionError, match="did not exit successfully"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_rejects_receipt_one_nanosecond_after_deadline(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    late_ns = payload["session_deadline_epoch_ns"] + 1
    payload["receipt_written_epoch_ns"] = late_ns
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    _set_mtime_ns(receipt, late_ns)
    _set_mtime_ns(review, late_ns + 1)

    with pytest.raises(AssertionError, match="after its 120-second deadline"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_orders_receipt_and_review_within_same_second(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    receipt_ns = os.stat(receipt).st_mtime_ns
    review_ns = receipt_ns + 1
    _set_mtime_ns(review, review_ns)
    if review_ns // 1_000_000_000 != receipt_ns // 1_000_000_000:
        pytest.skip("filesystem timestamp resolution cannot represent same-second ordering")

    verify_clearance(identity, archive, manifest, receipt, review)

    _set_mtime_ns(review, receipt_ns)
    with pytest.raises(AssertionError, match="predates the Phase 3A receipt"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_rejects_non_authoritative_pass_text(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    review.write_text("**Verdict:** PASS\n", encoding="utf-8")
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    with pytest.raises(AssertionError, match="only one canonical Overall Verdict section"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_rejects_contradictory_verdict_declaration(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    review.write_text(
        review.read_text(encoding="utf-8") + "\n**Verdict:** HOLD\n",
        encoding="utf-8",
    )
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    with pytest.raises(AssertionError, match="canonical Overall Verdict|contradictory verdict declaration"):
        verify_clearance(identity, archive, manifest, receipt, review)


@pytest.mark.parametrize(
    "heading",
    [
        "## Verdict",
        "### Overall Verdict",
        "## Overall Verdict: HOLD",
        "## Final Verdict",
        "## Overall Verdict",
    ],
)
def test_phase3a_clearance_rejects_alternate_verdict_heading(tmp_path, heading):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    review.write_text(
        review.read_text(encoding="utf-8") + f"\n{heading}\nHOLD\n",
        encoding="utf-8",
    )
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    with pytest.raises(AssertionError, match="only one canonical Overall Verdict section"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_rejects_bold_alternate_verdict_heading(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    review.write_text(
        review.read_text(encoding="utf-8") + "\n**Verdict**\nHOLD\n",
        encoding="utf-8",
    )
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    with pytest.raises(AssertionError, match="only one canonical Overall Verdict section"):
        verify_clearance(identity, archive, manifest, receipt, review)


@pytest.mark.parametrize(
    "heading",
    [
        "## Overall Verdict: HOLD",
        "##Overall Verdict",
        "##  Overall Verdict",
        " ## Overall Verdict",
        "## Overall Verdict ",
    ],
)
def test_phase3a_clearance_rejects_noncanonical_verdict_heading_spacing(tmp_path, heading):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    content = review.read_text(encoding="utf-8").replace(
        "## Overall Verdict\nPASS", f"{heading}\nPASS", 1
    )
    review.write_text(content, encoding="utf-8")
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    with pytest.raises(AssertionError, match="only one canonical Overall Verdict section"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_rejects_bold_final_verdict(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    review.write_text(
        review.read_text(encoding="utf-8") + "\n**Final Verdict:** HOLD\n",
        encoding="utf-8",
    )
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    with pytest.raises(AssertionError, match="canonical Overall Verdict section"):
        verify_clearance(identity, archive, manifest, receipt, review)


@pytest.mark.parametrize(
    "row",
    [
        "| Final Verdict | HOLD | Conflicting outcome |",
        "| Final Verdict: | HOLD | Conflicting outcome |",
        "| Final Verdict: HOLD | Conflicting outcome |",
        "| Final Verdict: **HOLD** | Conflicting outcome |",
        "| Final Verdict | **HOLD** | Conflicting outcome |",
        "| Verdict HOLD | Conflicting outcome |",
    ],
)
def test_phase3a_clearance_rejects_multicolumn_table_verdict(tmp_path, row):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    review.write_text(
        review.read_text(encoding="utf-8") + f"\n{row}\n",
        encoding="utf-8",
    )
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    with pytest.raises(AssertionError, match="contradictory verdict declaration"):
        verify_clearance(identity, archive, manifest, receipt, review)


@pytest.mark.parametrize(
    "field",
    [
        "timeout_smoke_child_cleanup_required",
        "analysis_python_cleanup_required",
        "timeout_smoke_child_pid",
        "timeout_process_pid",
        "analysis_python_pid",
    ],
)
def test_phase3a_clearance_rejects_missing_cleanup_or_pid_evidence(tmp_path, field):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    receipt_ns = payload["receipt_written_epoch_ns"]
    payload.pop(field)
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    _set_mtime_ns(receipt, receipt_ns)
    _set_mtime_ns(review, receipt_ns + 1_000_000_000)

    with pytest.raises(AssertionError, match="missing required fields"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_rejects_non_boolean_cleanup_evidence(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    receipt_ns = payload["receipt_written_epoch_ns"]
    payload["analysis_python_cleanup_required"] = "false"
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    _set_mtime_ns(receipt, receipt_ns)
    _set_mtime_ns(review, receipt_ns + 1_000_000_000)

    with pytest.raises(AssertionError, match="does not confirm analysis_python_cleanup_required=False"):
        verify_clearance(identity, archive, manifest, receipt, review)


@pytest.mark.parametrize("pid", ["not-a-pid", "0", True])
def test_phase3a_clearance_rejects_malformed_pid_evidence(tmp_path, pid):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    receipt_ns = payload["receipt_written_epoch_ns"]
    payload["analysis_python_pid"] = pid
    receipt.write_text(json.dumps(payload), encoding="utf-8")
    _set_mtime_ns(receipt, receipt_ns)
    _set_mtime_ns(review, receipt_ns + 1_000_000_000)

    with pytest.raises(AssertionError, match="invalid PID evidence: analysis_python_pid"):
        verify_clearance(identity, archive, manifest, receipt, review)


def test_plan_revision_verification_requires_the_exact_reviewed_revision(tmp_path):
    plan = tmp_path / "review_plan.md"
    plan.write_text("**Plan revision:** 2.19 proposed.\n", encoding="utf-8")

    result = verify_plan_revision(plan, expected_revision="2.19", expected_sha256=_sha(plan))

    assert result["revision"] == "2.19"
    assert result["sha256"] == _sha(plan)


def test_plan_revision_verification_rejects_old_or_duplicate_revision(tmp_path):
    plan = tmp_path / "review_plan.md"
    plan.write_text("**Plan revision:** 2.17 proposed.\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="must be exactly 2.19"):
        verify_plan_revision(plan)

    plan.write_text(
        "**Plan revision:** 2.19 proposed.\n**Plan revision:** 2.19 proposed.\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="must be exactly 2.19"):
        verify_plan_revision(plan)


def test_plan_revision_verification_rejects_changed_content_under_same_revision(tmp_path):
    source_plan = Path(__file__).resolve().parents[1] / "Paper/reviewer_revision_plan.md"
    copied_plan = tmp_path / "review_plan.md"
    copied_plan.write_bytes(source_plan.read_bytes())
    verify_plan_revision(copied_plan)

    copied_plan.write_text(
        copied_plan.read_text(encoding="utf-8") + "\nAdditional unreviewed wording.\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="design-reviewed SHA-256"):
        verify_plan_revision(copied_plan)


def test_phase3a_plan_snapshot_preserves_original_reviewed_identity():
    identity = verify_phase3a_plan_snapshot()
    assert identity["revision"] == "2.17"
    assert identity["sha256"] == "379fcd0408e77a25f04645991cbf4cdc7f338042223d2a34cc2e4b4ecab1eb76"


def test_phase3a_clearance_ignores_fenced_verdict_examples(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    review.write_text(
        review.read_text(encoding="utf-8") + "\n```text\n## Overall Verdict\nHOLD\n```\n",
        encoding="utf-8",
    )
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    verify_clearance(identity, archive, manifest, receipt, review)


def test_phase3a_clearance_allows_per_criterion_verdict_section(tmp_path):
    identity, archive, manifest, receipt, review = _phase3a_files(tmp_path)
    review.write_text(
        review.read_text(encoding="utf-8") + "\n## Criterion Verdicts\n- C1: PASS\n- C2: PASS\n",
        encoding="utf-8",
    )
    _set_mtime_ns(review, os.stat(receipt).st_mtime_ns + 1)

    verify_clearance(identity, archive, manifest, receipt, review)
