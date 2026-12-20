# Reviewer-Response Project Status

**Updated 2026-12-17 (Claude Code took over from Codex).** The multi-attempt gated process (Phase 3B attempts 6–12) was replaced by direct full-map measurements. The root cause of the attempt 6–12 saved-output mismatches was found: the decoder runs a single Adam optimizer on the batch-mean loss, so outputs depend on which pixels are decoded together. Decoding whole maps reproduces the saved predictions (median difference below 1e-14 deg, max 0.2 deg).

| Deliverable | Location | Status |
| --- | --- | --- |
| Marked manuscript (red additions, struck deletions, UG notes) | `Manuscript_check/Submit_version_revision1_marked/main.pdf` | Drafted; 47 pp; builds clean |
| Response letter | `Manuscript_check/Submit_version_revision1_marked/response_to_reviewers.pdf` | Drafted; all comments answered |
| Point-by-point answers and open decisions | `Paper/reviewer_response_point_by_point.md` | Done |
| Checklist | `Paper/reviewer_action_checklist.md` | All items ticked (drafted, pending author approval) |
| Clean candidate | `Manuscript_check/Submit_version_clean` | Untouched |

**New analyses (scripts in `analysis/`, outputs in `analysis/out/`):**
- `reviewer_split_section_adjacency.py`
- `reviewer_transfer_dataset_statistics.py`
- `reviewer_boundary_precision_recall_table.py`
- `run_reviewer_decoder_diagnostics_fullmap.py`
- `reviewer_decoder_table_resolution_sweep.py`
- `reviewer_decoder_warmstart_check.py`
- `reviewer_decoder_batch_size_check.py`

**Decisions (taken 2026-12-17/18):** adjacency disclosed with the CoNi/Ti-Al transfers as evidence; old timings traced to the earlier tensor-product model (reproduced exactly from the archived checkpoint); 3 deg added and ED Table 2 rebuilt as five-seed means; published decoder kept; both experiments run.

**Reviewer experiments (done 2026-12-18):**
- Input-noise robustness: `analysis/reviewer_input_noise_robustness.py` -> `analysis/out/reviewer_input_noise_robustness/`; ED Table 6, Discussion, response R2 minor 3.
- Training-set size: runs in `experiments/reviewer_trainsize/` (built by `reviewer_make_training_subsets.py`, `reviewer_make_trainsize_configs.py`), scored by `analysis/reviewer_trainsize_score.py` -> `analysis/out/reviewer_trainsize_score/`; ED Table 7, Discussion, response R1-6.
- Co-author doc updated: `Paper/Reviewer_responses_for_coauthor_discussion.docx`.

**Still open:** see `Paper/revision_open_items.md` (running list of to-dos, decisions and caveats).

The superseded Codex phase records remain in `Paper/reviews/` and `Paper/reviewer_revision_plan.md`.

---

# Project: unified IN718 configuration (rev U1, drafted 2026-12-19 01:45)

## At a glance
- **Goal (user, 2026-12-19):** "aim for the cleaner story": IN718 SG-SRAN uses the same configuration as Ti-6Al-4V, and every manuscript/response item that depends on the IN718 SG-SRAN model is regenerated.
- **Success:** every item in the dependency inventory (below) is regenerated from the unified model or explicitly marked unchanged with reason; marked manuscript and response build; numbers reproduce from scripts; independent completion review passes.
- **Milestones:** U1 choose config → U2 train → U3 rerun analyses → U4 figures → U5 text → U6 completion review.
- **Cleared:** 6 of 6. Remaining outside this project: co-author approval of wording; clean (unmarked) copy; commit when Umang asks. **Last verified:** 2026-12-19 15:00.
- **Decision for Umang:** none open (Fig. 2 caption fix approved and applied).
- **Inventory source:** subagent report 2026-12-19 (summarised in U2-U5 rows); invariant: Ti-6Al-4V SG-SRAN and all baselines unchanged.

## Candidate configs
- **C1 (preferred): "ti64conv"**: 5x5 window, 5 deg, Ti-6Al-4V conv block (lr k3; 1 HR conv k3, residual 0.2), 27,076 params. Only remaining differences from Ti-6Al-4V: batch size (2 vs 5), symmetry/embedding degree (l4 vs l6). Runs `experiments/reviewer_cluster_threshold/IN718/sgsran_w5_cluster5deg_ti64conv_s4{2..6}`.
- **C2 (simpler alternative, already five-seed): "w5c5"**: 5x5, 5 deg, IN718 conv block (lr k5; 2 HR k7, 0.3), 27,172 params. Five-seed panel done: 2.56 +- 0.10, BF1 0.656, CompF1 0.905. Keeps a per-material conv difference.

## Milestone checklists

| ID | Item | Status | Dependencies | Pass condition and expected evidence | Observed evidence and source | Owner | Next action or blocker |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U1-1 | Score C1 s42 (clean, scatter 1/2 deg, misindex 5/10%) + full panel | 🟢 | training s42 | JSON `reviewer_cluster_threshold_sweep/IN718_cluster5deg_ti64conv.json` + panel json | C1 s42 2.582/BF1 0.669; analysis/out/reviewer_in718_w5c5_full_panel | Claude | wait ~03:30 |
| U1-2 | Five-seed C1 panel | 🟢 | C1 s43-46 training (~03:30) | `reviewer_in718_w5c5_full_panel/` ti64conv rows, mean+-SD | 2.570±0.042, BF1 0.668; c1_aggregate.json | Claude | infer+eval when done |
| U1-3 | **Gate: adopt C1** | 🟢 | val losses | **Rule rev U2 (recorded 2026-12-19 01:50, before any C1 test scoring; no ti64conv file in reviewer_cluster_threshold_sweep/ at that time):** C1 is adopted on principle (shared settings with Ti-6Al-4V), not on test scores. Guard = validation non-inferiority: C1 five-seed mean best val loss <= published mean + 1 SD = 1.671 + 0.026 = 1.697e-3 (from checkpoints/history.json). Test metrics are reported, never used to choose. If C1 is marginally worse than C2 on test but passes the guard, C1 stays. Scatter: report-only (mechanism already shown on submitted model), not a gate. Superseded rule rev U1 (test-based thresholds) withdrawn after design review D1/D3. | Best val so far (x1e-3): C1 s42-46 = 1.644, 1.680, 1.680, 1.662, 1.657, mean 1.665 (running minima, can only fall) <= 1.697 -> **PASS; C1 adopted 01:50.** Published 1.677, 1.640, 1.702, 1.650, 1.686 (1.671 +- 0.026). | Claude | re-check final val when s43-46 finish |
| U2-1 | Five seeds of chosen config | 🟢 | U1-3 | 5 best_model.pt, 150 epochs each | s42-46 150 ep, best_model.pt | Claude | wait |
| U2-2 | IN718 x2 and x8 scaling, s42 | 🟢 | U1-3 | configs cloned from published x2/x8 with only window/threshold/conv changed; paths verified | x2/x8 150 ep | Claude | |
| U2-3 | No-routing controls (bicubic, nearest) x5 seeds | 🟢 | U1-3, bug fix | architecture identical to C1 except routing module (checkpoint key/shape diff) | 10 runs 150 ep | Claude | |
| U2-4 | Training-size SG-SRAN IN718 subsets 50/25/10/5/2/1% (equal steps) | 🟢 | U1-3 | same subsets as existing runs; only model block changed | 6 subsets to target epochs | Claude | 1% longest (~4-5 h) |
| U3-1 | Table 1b, Table 2 rows (five seeds) | 🟢 | U2-1 | evaluate_single_sgsran_summary + aggregate; comp F1 five-seed AND s42 | u3_1_table1b_table2 | Claude | |
| U3-2 | ED Table 1 composition (s42) | 🟢 | U2-1 | evaluate_boundary_spurious_composition | u3_2_ed_table1_composition | | |
| U3-3 | ED Table 2 boundary P/R 2/3/5/10 deg five seeds | 🟢 | U2-1 | reviewer_boundary_pr_five_seed.py repointed | u3_3_ed_table2_boundary_pr | | |
| U3-4 | CoNi zero-shot: new exp dir (architecture fields + checkpoint), inference, Table 3a/b, ED Table 4 | 🟢 | U2-1 | config fields diffed vs source run before inference | u3_4_coni_zeroshot | | |
| U3-5 | ED Table 5 decoder diagnostics IN718 (4 scripts, identity JSON repointed) | 🟢 | U2-1 | | u3_5_ed_table5_decoder (CUDA identity = published dict) | | |
| U3-6 | ED Table 6 input noise IN718 SG-SRAN row | 🟢 | U2-1 | reviewer_input_noise_robustness.py SG-SRAN only | u3_6_ed_table6_input_noise | | |
| U3-7 | ED Table 7 training size IN718 SG rows | 🟢 | U2-4 | reviewer_trainsize_score.py | u3_7_ed_table7_trainsize | | |
| U3-8 | No-routing aggregate (Results L290, Methods L464) | 🟢 | U2-3 | aggregate_no_routing_seed_ablation.py | u3_8_no_routing (0.444/0.425) | | |
| U2-5 | C1 s42 all-epochs run for ED Fig 6b | 🟢 | U1-3 | save_every 1 | 150 ep, epoch ckpts | Claude | |
| U3-9 | Stagewise numbers (98.0%, <=0.02 deg) | 🟢 | U2-1 | locate/rewrite generator; panel b needs epoch checkpoints (retrain s42 with epoch ckpts or drop panel b) | u3_9_u4_5_stagewise (99.7%) | | |
| U3-10 | ED sensitivity table: window x threshold x conv (sweep + C1/C2 five-seed + published) | 🟢 | U1 | new table, answers R1-5 | u3_10_sensitivity_table -> ED Table 8 | | |
| U4-1 | Fig 4a IN718 SG-SRAN column | 🟢 | U2-1 | rerun patch comparison + renderer | figs installed | | |
| U4-2 | ED Fig 3a | 🟢 | U2-1 | render_current_nmi_model_figures | figs installed | | |
| U4-3 | ED Fig 4 scaling | 🟢 | U2-2 | scaling panel + grouped bars (fix stale CSV path) | grouped bars re-rendered, installed | | |
| U4-4 | ED Fig 5 mechanism walkthrough (5x5) | 🟢 | U2-1 | re-execute notebook copy | 5x5 walkthrough installed | | |
| U4-5 | ED Fig 6 stagewise | 🟢 | U3-9 | | installed, scale bar fixed | | |
| U4-6 | Fig 2 block diagram (user-made, 9x9) | 🟢 | | caption says illustrative 9x9; or Umang redraws | caption fix approved by Umang and applied | Umang | |
| U4-7 | ED Fig 7a CoNi | 🟢 | U3-4 | | installed | | |
| U5-1 | Results/Discussion/Abstract/Intro numbers, rankings, ratios (~576x etc.) | 🟢 | U3, U4 | every inventory C item resolved | pass A + review PASS | | |
| U5-2 | Methods config statements (L207-253, L371, L464) rewritten to unified config | 🟢 | U1-3 | | pass A | | |
| U5-3 | Scatter limitation passage + R2-m3 rewritten (threshold sweep as evidence) | 🟢 | U3-6, U3-10 | | pass A/B | | |
| U5-4 | Response letter R1-3, R1-5, R1-6, R1-9, R2-1..3, R2-m3 | 🟢 | U3 | | pass B + review fixes | | |
| U5-5 | Companion docs: point-by-point md, co-author docx/Google Doc, open items | 🟢 | U5-4 | | md (pass B); docx rebuilt (Paper/Reviewer_responses_for_coauthors.docx, backup *_pre_unified.docx); new Google Doc "Response to reviewers: summary for co-authors (19 Dec 2026, unified IN718)", old one renamed [SUPERSEDED 19 Dec], not deleted; revision_open_items.md updated | | |
| U6-1 | Independent completion review | 🟢 | all | reviewer reproduces decision-critical numbers | U6 review: no blocking; F1-F5 fixed 2026-12-19 15:00 | reviewer | |

## Rules
- Every cloned config: rewrite all paths containing the source run name; grep none remain; confirm checkpoints appear in the new folder within 2 min.
- New runs and outputs on /data3 (symlinked); check `df -h /data` before launching.
- Published-model outputs are kept, not overwritten; new outputs go to new dirs/files.

## Design review (2026-12-19 01:45, fresh reviewer) and responses
Verdicts: gate REVISE, inventory REVISE, retrain REVISE, batch size PASS (careful wording), sequencing REVISE, honesty REVISE.
- D1/D2/D3 gate on test -> replaced by validation rule (U1-3, rev U2).
- D4 report all variants (published, C2, C1, sweep) with seed counts; C2 s42 numbers from the original weights are footnoted (checkpoint overwritten; s42_rerun exists).
- D5 timings, D6 parameter counts and ratios (print from code), D7 every 9x9/36x36 mention (incl. ED Fig 5 probe panels b-e), D8 Methods tau_c and conv statements, D9 scatter passage/R2-m3 as "submitted model" history, D10 script-checked ranking claims -> added to U3/U5.
- D11 unchanged items marked: code/data availability (ship C1 checkpoint), dictionary sizes, ED Table 3, encoder round-trip.
- D12-D14 retrain no-routing (10), training-size (50/25/10/5/2/1%, 100% = C1 s42), scaling x2/x8. D15 C1 s42 all-epochs run for ED Fig 6b.
- D16 wording: "identical architecture and hyperparameters except symmetry-fixed components and batch size"; config diff C1 vs Ti64 to be listed. D17-D19 generator script (analysis/reviewer_make_unified_configs.py), path checks, all outputs on /data3. D20 figures from canonical C1 s42 best_model. D21-D23 disclose model change in response intro + R1-5; sweep described as sensitivity, not tuning; flag to co-authors.

## Finding 2026-12-19 02:05: published no-routing controls were not architecture-matched (pre-existing bug)
- `training/train_iso_embedding_sr_attn.py` (and `inference/infer_iso_embedding_sr_attn.py`) filtered config kwargs by `inspect.signature(cls.__init__)`. `IsoEmbedding4x4NoRouting*` (models/SR_4x4_no_routing.py) has `__init__(self, *args, **kwargs)` with no forwarded signature, so EVERY config value was dropped and the control was built from code defaults: embedding_mode tensor_product (not direct_reynolds), no isometric calibration, conv kernels 5/7, residual 1.0, decoder 6 starts/25 steps, etc.
- Evidence: published no-routing checkpoints have conv output_mask 14 and tp.weight (8,) (tensor-product encoder); the full model has 9 and (1,). Train logs print the resolved config, which hid this.
- Affected: IN718 no-routing s42-46 (Results L290 "0.445 / 0.425 vs 0.656", Methods L464 "encoder ... fixed"), Ti-6Al-4V no-routing seeds (not cited in the paper), IN718 diagnostics no-routing run. Main models (4x4, 2x2, 8x8) set `__init__.__signature__` explicitly and are unaffected (C1 vs C2 param counts differ as expected).
- Fix: `_init_param_names()` walks the MRO when `__init__` takes **kwargs. Applied in trainer and inference loader. New no-routing runs: conv shapes identical to C1 full model, 30 trainable params.
- Paper: replace the IN718 no-routing numbers with the retrained, architecture-matched controls; state in the response that the control was rerun because the earlier version inadvertently used a different encoder. Flag to co-authors.

### Update 2026-12-19 05:15 — U1 C1 seed 42 scored
- C1 (5x5, 5 deg, Ti64 conv) s42 full panel: mean 2.582, median 0.584, p95 1.694, BF1 0.669, comp F1 0.894, interior/band 0.58/5.19, PSNR 20.34, SSIM 0.721. Noise: scatter 2 deg 2.91/0.667; misindex 10% 5.25/0.464.
- C2 s42 rerun reproduces the original C2 s42 (2.561/0.656 vs 2.56/0.657), so the overwrite incident did not change any reported number.
- C1 s43-46 panel job (b0hg96s5f) still running; s44 and s46 evals done, s43 and s45 pending.
- Executor agent for U3/U4 driver is paused on a Bash permission prompt.

### Update 2026-12-19 08:00 — U1-1/U1-2 C1 five-seed panel complete
- C1 five seeds (42-46), mean ± SD: error 2.570±0.042, median 0.584, p68 0.779, p95 1.687, BF1 0.668±0.003, comp F1 0.894±0.002, interior/band 0.582/5.16, PSNR 20.37, SSIM 0.721. Published w9c2: 2.599±0.063, BF1 0.658±0.002, comp F1 0.894.
- Noise (5 seeds): scatter 1 deg 2.68/0.667; scatter 2 deg 2.91/0.665; misindex 5% 3.63/0.567; misindex 10% 5.11/0.473.
- U1-3 final validation gate: best val ×1e-3 = 1.644, 1.680, 1.680, 1.661, 1.657; mean 1.665 ≤ 1.697 → PASS (unchanged).
- Sources: analysis/out/reviewer_in718_w5c5_full_panel/c1_aggregate.json; analysis/out/reviewer_cluster_threshold_sweep/IN718_C1_5seed_noise_aggregate.json.

### Update 2026-12-19 08:15 — U2 training complete; U3/U4 regeneration launched
- All 19 U2 runs reached their target epochs, and each has a best_model.pt (no-routing ×10, scaling x2/x8, allepochs, train 50/25/10eq/5eq/2/1 %).
- No-routing best val ×1e-3: bicubic 2.49–2.54, nearest 3.01, vs routed C1 1.64–1.68.
- Executor agent stopped after it had waited 6 h at a permission prompt. It had already written the driver (analysis/reviewer_unified/run_all.sh plus step scripts, no README). I reviewed the scripts: they make no network calls, delete nothing, and write only under analysis/out/reviewer_unified_C1 and the new CoNi dir on /data3.
- Launched all steps in 6 parallel chains on GPUs 0–5 (scratchpad run_unified.sh).

### Update 2026-12-19 11:45 — U3/U4 regeneration: first pass partial, fixes, relaunch
- The first-pass job (bf2ah7d9y) was killed when the session ended at about 08:40. Steps that completed: param_counts, config_diff, u3_1, u3_2, u3_3, u3_4 (CoNi infer, metrics, composition, p68), u3_6 noise.
- Fixes made to the driver scripts:
  - (a) Path assertions compared symlink paths with /data3 real paths; they now use realpath (u3_9, u4_1, u4_2, u4_4, u4_7).
  - (b) Decoder identity check (u3_5): the C1 dictionary cache has a different hash because recalibration changes beta by about 1e-11. Its quaternions match the published ones to 6e-8 (up to sign) and its features to 2e-7. The check now requires numerical equivalence and records both hashes.
  - (c) u4_3: the published scaling CSV carries the display label "Atindama"; it is now mapped back to its method key.
  - (d) u4_1: the Open718 HR block moved out of Paper/EBSD_SR_Nature_v3; the step now reads the identical copy (md5 94dd6c4c) in Paper/Submit_version_all.
- Relaunched the unfinished and failed steps (banxoo4lh, GPUs 0–6).
- Results so far:
  - Boundary P/R/F1, five seeds, 5 deg: C1 0.669/0.667/0.668 vs submitted 0.666/0.651/0.658; Ti64 0.698/0.589/0.639.
  - CoNi zero-shot: C1 mean 1.576, median 0.228, BF1 0.683, comp F1 0.840, p68 0.326, PSNR 22.69; still ranked 1st on mean, median and p68. The paper shows 1.59 / 0.23 / 0.670 / 0.834 / 0.29(?).

### Update 2026-12-19 — U4-6 Fig. 2 caption (user approved the caption-only fix)
- In sections/02_results_new.tex (Fig. 2 / fig:arch caption), added in red after "uses a 9×9 support bank around the marked LR pixel": ", enlarged for legibility; the trained IN718 and Ti-6Al-4V models both use a 5×5 support window (Methods)". The figure itself is unchanged. main.tex compiles cleanly (latexmk rc=0).
- Left for the U5 text pass: Results L17 "(for instance, the 9×9 bank shown in Fig. 2)"; caption L32 "refined at HR according to the material-specific configuration"; ED Fig. probe_routing (06_extended_data L102–114, 9×9 panel), which gets regenerated by u4_4.

### Update 2026-12-19 11:55 — progress check
- Done: u4_1 Fig 4a SG-SRAN column, u4_2 ED Fig 3a, u4_3 scaling, u4_4 walkthrough, u4_7 CoNi figure (plus the earlier steps).
- u3_5 decoder: identity was captured on CPU, but the diagnostics run on CUDA. CPU and CUDA calibration pick different cached tables; they are numerically identical, but their hashes differ. Capture now runs on cuda:0 and selects the published table (c41d08) exactly. The stale fullmap dir was moved to fullmap_failed_cpu_identity_*. Rerun byzkmo55c is in progress.
- Running: u3_7 training-size scoring (GPU0), u3_9 stagewise decoding (GPU6, 21/147 at 11:46; ETA ~14:00), then u4_5 Fig 6. u3_8 no-routing is 3/10 done; nearest s42–46 are split onto GPUs 4/5/7 (bjfl282se), and the main loop handles bicubic s45/s46. ETA ~13:30.
- Remaining after compute: U5 manuscript + response letter edits, companion docs, U6 independent completion review.

### Update 2026-12-19 12:35 — U3-8 no-routing (corrected, architecture-matched, 5 seeds) complete
- Corrected controls, 5 seeds:
  - bicubic: mean 4.404±0.001, p95 41.1, BF1 0.444, CompF1 0.699
  - nearest: mean 4.419±0.003, p95 46.8, BF1 0.425, CompF1 0.807
  - routed C1: 2.570 / 1.69 / 0.668 / 0.894
- Published (mismatched) IN718 controls: bicubic 4.50 / BF1 0.445; nearest 4.52 / 0.425. The conclusion survives the bug fix almost unchanged.
- The nearest no-routing control reproduces plain nearest interpolation (BF1 0.425, CompF1 0.807, table rows L151). Without routing, the latent pipeline adds essentially nothing over interpolation.
- The published Ti64 no-routing controls (analysis/out/no_routing_seed_ablation_20260723) are degenerate (mean ~64 deg) because of the same bug. No manuscript text cites them (grep-checked); the response letter should not cite them either. Not retrained.
- Text to change in U5:
  - Results L287–291: numbers and "single component" wording; 0.656 becomes 0.668.
  - Methods L464: "single-seed protocol" becomes five seeds; add a disclosure sentence.
- Source: analysis/out/reviewer_unified_C1/u3_8_no_routing/ (aggregate from analysis/aggregate_no_routing_seed_ablation.py).

### Update 2026-12-19 ~12:20 — U3-5 decoder diagnostics (C1 s42) complete
- Source: analysis/out/reviewer_unified_C1/u3_5_ed_table5_decoder/ed_table5_summary.json.
- Identity: C1 on CUDA selects the published dictionary c41d08 exactly.
- End-to-end 6.95 s per patch (published 6.97); encoder 2.37 ms; backbone 11.3 ms (published 18.1; smaller conv block).
- One start vs two starts: +0.005 deg (range 0.004–0.007), 5.27 vs 6.94 s.
- Four starts: −0.003 deg, at 10.0 s.
- These match the published values to within 0.001 deg; only the backbone time changes.

### Update 2026-12-19 12:35 — U5 pass A (fork) done; U4 figures installed
- Pass A edits: Results, Methods, Discussion, Abstract, Intro, Table 1b/2/3, ED Tables 1/2/6, ED Fig 4/5 captions; red markup; latexmk rc=0. The change log with source files is in the fork's report (summarised in the user update).
- Ranking flips:
  - IN718 median: QEDSR → SG-SRAN
  - CoNi Boundary F1: HAN → SG-SRAN
  - CoNi interior: SG-SRAN → QEDSR
  - CoNi composition recall: SAN → SG-SRAN
- No flip: composition F1 is still led by SAN (IN718 0.899 vs 0.894; CoNi 0.844 vs 0.840).
- Paper contract found at Paper/.github_mirror/EBSD_SR_Nature_v3/CLAUDE.md (the path in the root CLAUDE.md is stale).
- Figures replaced in Manuscript_check/.../figs; originals kept in figs/_pre_unified_C1/:
  - ocrp_mechanism_walkthrough (5x5 now), in718_direct_reynolds_model_comparison_ipfz, main_4x4_val_x230_lr_sr_hr_ipf, zero_shot_ipfz_all_methods_O
  - main_scaling: re-rendered with the grouped-bar renderer the paper uses, from current_scaling_C1.csv. The u4_3 line plot was the wrong layout. The pixel diff is confined to the IN718 panel; the Ti64 half is identical.
- Open check from pass A: the Ti64 scatter sentence "+1.0 deg vs 0.2–1.0" was kept, not re-verified.

### Update 2026-12-19 14:10 — all U2/U3/U4 computation complete; U5 pass B launched
- u3_7 training size (C1, s42), mean / BF1:
  - 100%: 2.581 / 0.669
  - 50%: 2.577 / 0.666
  - 25%: 2.538 / 0.667
  - 10% eqsteps: 2.546 / 0.668
  - 5% eqsteps: 2.566 / 0.668
  - 2%: 2.598 / 0.664
  - 1%: 2.617 / 0.660
  - Essentially flat down to 1% (+0.04 deg).
- u3_9 stagewise (C1 s42): routed share 99.7% (was 98.0%). HR refinement +0.006 deg (it slightly raises error). The second HR pass is identical to the first.
- u4_5 Fig 6 / ED stagewise figure: panel b now comes from C1 allepochs_s42 epoch 13; installed, original in figs/_pre_unified_C1/. Cosmetic issue: the scale-bar label "50 µm" is clipped at the right edge in panel b.
- u3_10 sensitivity table: C1 is the most robust to scatter (2 deg: 2.90 vs 6.41 submitted). It is the weakest under 10% misindexing (5.11 vs 4.75 submitted and 4.47 C2). Disclose.
- Pass B fork: stagewise, training size, decoder, a new ED sensitivity table, the response letter, and the point-by-point md.
- 14:25 Fig 6b scale-bar label fixed (render_fig8_stagewise_interpretability.py: fontsize 5.4, min box width 0.30); re-rendered and installed.

### Update 2026-12-19 14:40 — U5 pass B done; U6 completion review launched
- Pass B: stagewise (99.7%, +0.006 deg), ED Table 7 training size, decoder ED Table 5 / Methods / Discussion (6.95 s, 2.4 / 11.3 ms), new ED Table 8 (configuration sensitivity, discloses the weaker 10% misindex result), Results L53 threshold wording, full response letter (general note + R1-3/5/6/9, R2-1/2/m3), point-by-point md. Both PDFs compile.
- Weaker claims now stated: 10% misindex 5.11 vs 4.75; HR refinement +0.006; the 25% data gain is now −0.04 (was −0.12).
- U6: fresh general-purpose reviewer launched with the checklist and the primary evidence paths.
- Still to do after review: fixes, then the co-author docx and the Google Doc (Paper/Reviewer_responses_for_coauthors.docx), and revision_open_items.md.

### Update 2026-12-19 14:40 PST — project closed
- U6 findings fixed:
  - F1: "before any test-set evaluation" now reads "before the retrained models were evaluated on the test set" (Methods; letter). The Methods text also notes that the Table 8 sensitivity runs were test-scored earlier, and that C1 was chosen because it matches Ti64.
  - F2: milestone rows updated.
  - F3: docx, Google Doc and open items done.
  - F4: ED Fig 4 caption notes that its bars are seed-42 values.
  - F5: Methods L227 "fine boundary networks"; Table 8 seed superscripts.
- Both PDFs compile (rc=0, 0 undefined refs).
- New Google Doc id 1MCHbOKfoKY5TDfILhiB_dB5OvQIew5JEJDh1NnraiVY (private); old doc 1lrLAuZy... renamed [SUPERSEDED 19 Dec].
