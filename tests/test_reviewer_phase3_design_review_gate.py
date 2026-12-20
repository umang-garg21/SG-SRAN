import hashlib

import pytest

from analysis.reviewer_phase3_design_review_gate import validate_design_review


DESIGN = "a" * 64


def test_review_gate_accepts_one_canonical_pass_bound_to_design():
    review = (
        "## Overall Verdict\nPASS\n\n"
        f"**Design SHA-256:** `{DESIGN}`\n\n"
        "| Criterion | Verdict |\n|---|---|\n| Scope | PASS |\n"
    )

    validate_design_review(review, DESIGN)


@pytest.mark.parametrize(
    "review",
    [
        f"## Overall Verdict\nHOLD\n\n**Design SHA-256:** `{DESIGN}`\n",
        f"**Design SHA-256:** `{DESIGN}`\n\n## Overall Verdict\nPASS\n",
        f"## Overall Verdict\nPASS\n\nVerdict: HOLD\n\n**Design SHA-256:** `{DESIGN}`\n",
        f"## Overall Verdict\nPASS\n\n| Overall Verdict | HOLD |\n\n**Design SHA-256:** `{DESIGN}`\n",
        f"## Overall Verdict\nPASS\n\n**Design SHA-256:** `{'b' * 64}`\n",
        f"## Overall Verdict\nPASS\n\n## Final Verdict\nHOLD\n\n**Design SHA-256:** `{DESIGN}`\n",
    ],
)
def test_review_gate_rejects_hold_or_ambiguous_review(review):
    with pytest.raises(ValueError):
        validate_design_review(review, DESIGN)


def test_review_gate_requires_canonical_hash_format():
    wrong_digest = hashlib.sha256(b"different design").hexdigest()
    with pytest.raises(ValueError, match="exact design"):
        validate_design_review(
            f"## Overall Verdict\nPASS\n\n**Design SHA-256:** `{wrong_digest}`\n",
            DESIGN,
        )
