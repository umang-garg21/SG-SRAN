# Hook-Control Telemetry, Attempt 9 Revision 3

## Revision Notes

Revision 2 review found the launcher still pointed to the rev1 HOLD report and
the governing plan still showed Phase 3A as held. The launcher now requires the
rev3 PASS report before GPU preflight. Plan revision 2.18 records the completed
Phase 3A design and completion reviews and the current Phase 3B budget; it does
not change experimental scope or thresholds. The exact revision-2.17 plan is
preserved, and the Phase 3A verifier checks the existing receipt, runtime
identity, archive and completion report against that immutable snapshot.

## Objective

Measure the size and site distribution of the hooked-versus-unhooked full-map
control discrepancy that stopped attempt 8. This run is telemetry-only: it must
not compare feature paths, decode selected rows, or investigate query batching.
It does not change the 0.02-degree threshold or resolve attempt 7's saved-output
mismatch.

## Fixed comparison

Use the same IN718 Test sample 0, checkpoint, config, production dictionary,
saved LR/HR/SR inputs, and the exact 1,024 site coordinates pinned in the
attempt-7 result (`9cc78155dc6114879b817fc8717832d81127451f7136aaf7e83e564622d91302`).
Re-derive the nine attempt-7 full-map outlier coordinates from that result. The
attempt-8 result directory and receipt are preserved and must not be reused or
overwritten. Before any GPU work, compare attempt 9's current non-source input
identity with the identity in attempt 8's receipt. Require the same keys,
absolute paths, SHA-256 hashes and file sizes for the checkpoint, config,
runtime dictionary files, saved LR/HR/SR arrays, sample summary, Phase 3A
artifacts and all other non-source input records; require the same sample ID
and spatial shapes. Fail on any missing or changed field. Attempt 9 records the
hash of the attempt-8 receipt and the matched frozen-input identities. Require
every shared source file listed in attempt 8's receipt to retain its exact
hash except the two documented status-administration files: the reviewer plan
(updated to revision 2.18 without scientific-scope changes) and the Phase 3A
clearance verifier (updated to validate the preserved 2.17 snapshot). Record
the old/current hashes and reasons for those exceptions. All other shared
source files and the new attempt-9 runner, review, wrapper, launcher and tests
are captured before and after the run.

Reproduce attempt 8's execution order through its hook-control check: load the
fixed patch using the shared attempt-7 loader; construct the decoder only with
the fail-closed production-cache loader; recompute the no-grad probe features as
attempt 8 did; pass the original raw saved LR values to `forward_sr` so it
normalizes once; run the hooked full-map forward and then the same-seed
unhooked full-map repeat, each under outer `torch.no_grad()` and inner
`torch.enable_grad()`. Reset CPU and selected-device RNGs to 42 before both
forwards. Use the same 9x9 upsampler window, 65,536 full-map decoder inputs, two
decoder starts and 60 optimization steps. The pre-hook may only clone the
decoder input and must return `None`.

## Failure telemetry

Before testing the unchanged `max angular difference <= 0.02 degrees` gate,
compute the proper-O symmetry-aware angular difference between hooked and
unhooked predictions at every pinned site. Atomically write the following into
`run_state.json` under `hook_control_metrics`:

- number of measured sites and the complete ordered site-coordinate list;
- all 1,024 per-site angular differences in degrees;
- maximum, mean, median, 95th and 99th percentile;
- number of sites above 0.02 degrees and the coordinate(s) attaining the maximum;
- maximum absolute quaternion-component difference as a secondary diagnostic;
- the comparison status and elapsed time before the gate.

The supervisor's existing receipt must hash the final `run_state.json`. If the
maximum exceeds 0.02 degrees, retain these metrics, leave the result JSON absent,
and then raise so the supervisor records a failed terminal status and finalizes
the receipt. Do not proceed to feature comparison or query decode. If the gate
passes, write a telemetry-only result JSON with the same metrics and input/source
identities, then complete normally. Either outcome is only a repeatability
measurement; do not infer a cause from this pair alone.

## Preconditions and preservation

Require the exact independent design record to contain one standalone
Require the exact independent design record to contain one standalone
`Verdict: PASS` line and no other `Verdict:` line. Enforce this in the launcher,
tmux wrapper, and direct runner before GPU initialization or output creation;
the wrapper must refuse before it invokes the supervisor, which creates output
paths. Verify plan revision 2.18 and Phase 3A clearance against the preserved
revision-2.17 plan snapshot, receipt and independent completion review.
Also verify attempt-7
result/receipt/run-state consistency, exact attempt-8 frozen-input identity,
current input and source hashes, and production-cache identity. Use the
authorized A100 GPU 1 only if its UUID and idle check pass. Run in tmux with a
four-minute absolute deadline, 150-second runner cap, dedicated
output/receipt/log paths, TERM/finalization protection and child reaping. The
attempt-9 paths must be new and empty. Charge the full four-minute cap to the
conservative remaining Phase 3B budget, leaving 28 minutes for the five decoder
conditions. Do not run those conditions or edit the manuscript as part of this
milestone.

## Milestone checklist

| ID | Action and owner | Prerequisites | Pass condition | Evidence |
| --- | --- | --- | --- | --- |
| A9-D1 | Implement the telemetry-only repeat and fail-closed state update; orchestrator | This design | CPU tests verify all summary fields, ordered site records, exact attempt-8 input/shared-source identities, and metrics persist before the failure exception | Runner and focused tests |
| A9-D2 | Check isolated launch, timeout, receipt and source identity; orchestrator | A9-D1 | Four-minute session, 150-second runner cap, unique paths, review-gated launcher/wrapper/direct runner before output creation, reaped timeout and hashed run state | Wrapper, launcher and tests |
| A9-D3 | Independently review the exact design and implementation; strict independent reviewer | A9-D1, A9-D2, static tests | PASS with no blocking findings | `design_review_hook_control_telemetry_attempt9_rev3.md` |
| A9-E1 | Run once in tmux on the authorized idle A100; orchestrator | A9-D3 PASS and fresh preflight | Complete site metrics are in result JSON or the receipt-hashed run state; no downstream analysis runs | Attempt-9 result/state/receipt/log |
| A9-C1 | Independently review execution and telemetry; strict independent reviewer | A9-E1 | Verify hashes, completeness, and accurately describe magnitude/distribution without causal overclaim | Versioned completion review |

The attempt-9 completion review decides only whether this control pair appears
small/localized or substantial/broad enough to motivate another separately
designed diagnostic. It does not automatically clear the attempt-7 parity gate.
