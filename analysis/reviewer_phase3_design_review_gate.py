"""Fail closed unless an independent review gives an unambiguous PASS."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path


def validate_design_review(review_text: str, design_sha256: str) -> None:
    review_without_code = re.sub(
        r"(?ms)^(```|~~~)[^\n]*\n.*?^\1\s*$", "", review_text
    )
    verdict_heads = list(
        re.finditer(
            r"(?im)^ {0,3}(#{1,6})\s*((?:(?:overall|final)\s+)?verdicts?)\b([^\n]*)$",
            review_without_code,
        )
    )
    if len(verdict_heads) != 1 or verdict_heads[0].group(0) != "## Overall Verdict":
        raise ValueError("Review must contain exactly one canonical Overall Verdict heading")
    first_review_line = next(
        (line.strip() for line in review_without_code.splitlines() if line.strip()), ""
    )
    if first_review_line != "## Overall Verdict":
        raise ValueError("Overall Verdict must be the review's first non-empty line")
    if re.search(
        r"(?im)^\s*(?:[-*]\s*)?\*\*(?:(?:overall|final)\s+)?verdicts?\b[^*\n]*\*\*[^\n]*$",
        review_without_code,
    ):
        raise ValueError("Review contains a non-canonical bold verdict heading")

    tail = review_without_code[verdict_heads[0].end() :]
    verdict_lines = [line.strip() for line in tail.splitlines() if line.strip()]
    if not verdict_lines or verdict_lines[0] != "PASS":
        raise ValueError("Independent design review is not an unambiguous PASS")

    normalized = review_without_code.replace("**", "").replace("__", "")
    declarations = re.findall(
        r"(?im)^\s*(?:[-*]\s*)?(?:(?:overall|final)\s+)?verdict\s*[:=]\s*(PASS|HOLD|FAIL)\b",
        normalized,
    )
    table_verdicts = []
    for line in review_without_code.splitlines():
        if "|" not in line:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        cells = [re.sub(r"\s+", " ", re.sub(r"[*_`~]", "", cell)).strip() for cell in cells]
        verdict_columns = [
            i
            for i, cell in enumerate(cells)
            if re.fullmatch(r"(?i)(?:(?:overall|final)\s+)?verdict\s*:?\s*", cell)
        ]
        if any(
            re.match(r"(?i)^(?:(?:overall|final)\s+)?verdict(?:\s*:\s*|\s+)(PASS|HOLD|FAIL)\b", cell)
            for cell in cells
        ) or any(
            re.search(r"(?i)\b(?:PASS|HOLD|FAIL)\b", later)
            for index in verdict_columns
            for later in cells[index + 1 :]
        ):
            table_verdicts.append(line)
    if declarations or table_verdicts:
        raise ValueError("Review contains a non-canonical or contradictory verdict")
    if not re.search(
        rf"(?m)^\*\*Design SHA-256:\*\*\s+`{re.escape(design_sha256)}`\s*$",
        review_without_code,
    ):
        raise ValueError("Review does not bind the exact design SHA-256")


def verify_files(review_path: Path, design_path: Path) -> str:
    digest = hashlib.sha256(design_path.read_bytes()).hexdigest()
    validate_design_review(review_path.read_text(encoding="utf-8"), digest)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--design", type=Path, required=True)
    args = parser.parse_args()
    print(verify_files(args.review, args.design))


if __name__ == "__main__":
    main()
