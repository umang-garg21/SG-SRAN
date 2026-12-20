# SG-SRAN development timeline

Prepared 3 August 2026 from the shared Reynolds-QSR repository, the public
SG-SRAN repository, the shared running
notes, the supplied contribution documents and email, the timestamped Gemini
shares, and the current local manuscript and analysis files. Codex assisted
with the source reconciliation and document preparation **(AI-support)**.

## How to read this record

This is an evidence-based chronology, not a reconstruction from any one
author's later account. Git establishes that a file was present in a commit by
a named author; it does not establish who first proposed every idea in that
file. Meeting notes record discussions and assigned work, but their Google Docs
version history was not available for independent inspection. The Gemini and
Codex records document U.G.'s questions, requirements, design direction,
testing and integration **(AI-support)**. Generated answers, derivations and
code document the use of an AI tool within that process; they are not evidence
that every line was manually authored by U.G. Later contribution statements
are retrospective and are used only where they agree with contemporaneous
records.

The marker **(AI-support)** identifies every stage for which the supplied record
explicitly documents AI use. Its absence means that no AI use was established
from the supplied evidence; it does not assert that no tool was used.

The records support different kinds of attribution. A timestamped user turn
establishes what U.G. asked, supplied, challenged, or reported at that time; a
Gemini reply is an AI-generated explanation or draft produced within U.G.'s
research process **(AI-support)**. AI assistance does not transfer the resulting research role
to the tool or erase U.G.'s contribution. Where U.G. formulated the
project-specific problem, imposed the physical requirements, selected or
rejected proposed solutions, ran the code, diagnosed failures and integrated
the result, the record supports crediting U.G. with AI-supported ideation and
development. It does not establish that U.G. manually wrote every generated
line or independently derived every generated equation. A Git commit records
code under its stated author and date, but does not by itself establish the
origin of every idea in the code or the date on which it was first pushed to a
public server. Code or prose pasted into a later user turn is treated as
material supplied for discussion, not by itself as proof of manual authorship;
this applies in particular to Gemini drafts pasted back for analysis and to the
Claude passages explicitly identified in the December chat. These distinctions
are kept explicit below.

The two repositories overlap substantially. Identical and cherry-picked commits
are counted once:

- [warrenzamudio/Reynolds-QSR](https://github.com/warrenzamudio/Reynolds-QSR)
  is the branch-rich development record through 5 May 2026. Its default `main`
  branch stopped in October 2025, so the named development branches are material.
- [umang-garg21/SG-SRAN](https://github.com/umang-garg21/SG-SRAN) contains much
  of the shared history and the final development line from May through July.

Initials used below are U.G. (Umang Garg), W.Z. (Warren Zamudio), N.B. (Neal R.
Brodnik), J.G. (Joaquin Giorgi), S.D. (Samantha H. Daly), M.P.E. (McLean P.
Echlin), T.M.P. (Tresa M. Pollock), and B.S.M. (B. S. Manjunath). Author names
follow the [current submission source](../../Paper/Submit_version_clean/main.tex);
N.B.'s full name follows the
[earlier submission source](../../Paper/EBSD_SR_Nature_old/main_accepted.tex), and
J.G.'s follows the running notes and repository history.

## Evidence register

| Source | Evidentiary use | Limitation |
|---|---|---|
| [warrenzamudio/Reynolds-QSR](https://github.com/warrenzamudio/Reynolds-QSR) and [umang-garg21/SG-SRAN](https://github.com/umang-garg21/SG-SRAN) | Commit authors, dates, files and branch milestones. Every commit cited below was resolved against the local Git object database and checked for reachability from a current repository branch head on 3 August 2026. Authenticated read access to Reynolds-QSR was also verified on that date. | A commit establishes a repository milestone, not sole intellectual origin or manual authorship of every line. |
| [Shared running notes][running-notes] | Contemporaneous meeting topics, assignments and status checkpoints from September 2025 through June 2026. | The text was exported from the supplied Google document; its revision history was not available for inspection. |
| [December TFN/cubic-feature](https://share.gemini.google/vcGgGfRIAC0s), [TFN/feature-SR](https://share.gemini.google/dH8XGmyuDTrO), and [8 January compiled](https://share.gemini.google/hebJucdiiZNP) records | Timestamped U.G. prompts, AI replies, supplied code, run reports and debugging history **(AI-support)**. | Public shares were created later; the dates used here are the underlying turn timestamps. The 8 January item is a compiled copy, not an independent development sequence. |
| [Contribution draft][contribution-draft] and [30 July email][email-record] | Retrospective role statements and the request for this documented timeline. | These records state positions about contribution; they do not supersede contemporaneous technical evidence. The email attachment is private and local to the supplied workspace. |
| [14:57][snapshot-1457], [15:36][snapshot-1536], and [15:50][snapshot-1550] manuscript snapshots from 22 July | Paper-facing transition from global scalar normalization to per-block local-isometry calibration **(AI-support)**. | These are private local attachments outside Git; their recorded modification times and SHA-256 hashes are listed under evidentiary limits. |
| [Calibration notebook](../local_isometry_beta_calibration.ipynb) and [derivation note](../local_isometry_beta_calibration.tex) | Numerical and analytic verification of the coefficients produced by the automatic calibrator **(AI-support)**. | Both files are currently untracked. Their current modification times postdate the public merge and do not establish file-creation time. |
| [`reproduce_early_e3nn_encoder.py`](./reproduce_early_e3nn_encoder.py) | Reproduction of the early invariant-encoder evidence described below **(AI-support)**. | This verification script was prepared on 3 August 2026 and is not contemporaneous evidence of the December-January development. |
| [23 June technical-guide record](./attribution_sources/2026-06-23_technical_guide.md) and [1 July progress email](./attribution_sources/2026-07-01_progress_email.md) | U.G.'s late-June mathematical synthesis, circulation of the direct Reynolds approach, and contemporaneous report of completed finalization work. | The PDF metadata establishes its title, authorship and 22 June creation time; the 23 June transmission date and the 1 July email header/text are supplied by U.G. rather than independently exported email metadata. |

## Gemini source register

The dates below are the underlying conversation-turn timestamps converted to
Pacific time, not the later dates on which the public share links were created.

| Share | Underlying record | How it is used |
|---|---|---|
| [TFN and feature-SR record](https://share.gemini.google/dH8XGmyuDTrO) | 30 turns, 5 Dec 2025 13:10 PST to 24 Jan 2026 15:08 PST | **(AI-support)** Turns 1-2 date U.G.'s initial TFN study; turns 3-30 date the 22-24 January convolution, decoder, boundary and feature-space SR work. It is identical to the previously supplied [`BySxeJwUeIqy`](https://share.gemini.google/BySxeJwUeIqy) share and is counted once. |
| [December TFN and cubic-feature record](https://share.gemini.google/vcGgGfRIAC0s) | 74 turns, 18 Dec 2025 22:31 PST to 27 Dec 2025 20:33 PST | **(AI-support)** Turns 12-13, 20 and 26-32 apply irreps and Reynolds projection to EBSD; turns 45-73 cover the seeded `D^l(R)s_l` construction, reconstruction requirements, code iteration, external Claude suggestions and reported runs. |
| [8 January compiled record](https://share.gemini.google/hebJucdiiZNP) | One turn, 8 Jan 2026 00:21 PST | **(AI-support)** Contains a long pasted compilation of earlier TFN discussion. It corroborates what material U.G. retained by that date but is not counted as a new sequence of discoveries. |
| [28 July retrospective](https://share.gemini.google/TvjP3VJyf9TP) | Three turns, 28 Jul 2026 16:45-16:57 PDT | **(AI-support)** A later reconstruction based on uploaded material, not a primary record of the original work. [`hD5En2YpKdeR`](https://share.gemini.google/hD5En2YpKdeR) is a second public snapshot of this same conversation, not an independent account. |

## Necessary context before September 2025

The earliest located commit in the original repository is W.Z.'s 29 July 2025
implementation of Reynolds wrappers around quaternion-network layers
([`e447509`](https://github.com/warrenzamudio/Reynolds-QSR/commit/e447509d064bf549cbbd0fe270ae009ddb1408a1)).
U.G. corrected the einsum and equivariant wrappers on 29 July
([`ac81fcb`](https://github.com/warrenzamudio/Reynolds-QSR/commit/ac81fcb50795f68321e4af4188bfa47468fb007c)).
Later that day W.Z. recorded that the equivariant version worked and that the
new invariant version did not yet work
([`05e6105`](https://github.com/warrenzamudio/Reynolds-QSR/commit/05e6105cd33cbe8f52c945935d83f3a05c578a06)).
This Reynolds-inside-the-network track is the starting point for the September
timeline; it is not the final SG-SRAN encoder.

## Timeline

| Date | Development or decision | Documented participation | Relation to the final method | Primary evidence |
|---|---|---|---|---|
| **25 Nov 2024-28 Jul 2025** | The project was formulated as two-dimensional EBSD super-resolution in quaternion/orientation space rather than RGB. The group investigated Restormer, EDSR/Q-EDSR, 2D/3D QRBSA, symmetry-aware misorientation and Euclidean losses, Slerp, segmentation and grain guidance, attention, consistency/kernel/outlier losses, pixel shuffle, transposed convolution, random reference-frame augmentation and output pooling. In July, U.G. analyzed 100 reference-frame outputs and showed why scalar median pooling mixed different quaternion branches; the 8 July notes then assigned him to investigate Reynolds equivariant and invariant representations and incorporate them into the architecture. | U.G. carried out sustained formulation, implementation and diagnostic work, often through meetings and shared tasks with N.B. and J.G. The notes explicitly record those collaborators, so the work is not assigned solely to U.G. | These models and pooling schemes were not retained, but they established the final problem requirements: predict orientations directly, compare them under crystal symmetry, preserve boundaries and avoid fundamental-zone artifacts. This is the documented pre-W.Z. path that motivated the later Reynolds-based architecture. | [Running notes][running-notes], dated sections from 25 November 2024 through 8 July 2025. W.Z.'s first located project commit is [`e447509`](https://github.com/warrenzamudio/Reynolds-QSR/commit/e447509d064bf549cbbd0fe270ae009ddb1408a1) on 29 July 2025; his first appearance in the notes is 1 August 2025. |
| **2 Sep 2025** | The group discussed wrapping activations with Reynolds operators, group-aware pooling, and invariant networks. | The notes assign activation-layer work to U.G., group-aware pooling to N.B./W.Z., and invariant-network investigation to W.Z. | Continues the Reynolds-wrapped quaternion-network track. | [Running notes][running-notes] |
| **10 Sep 2025** | The team planned a code walkthrough and two invariant Reynolds tests. | U.G. was assigned the invariant implementation; W.Z. was assigned diagnosis of the invariance-test error. | Shows that invariant Reynolds work was shared and still unresolved. | [Running notes][running-notes] |
| **18 Sep 2025** | Quaternion/Farebrother matrix-expression comparisons were added. | W.Z. | Orientation-convention and quaternion groundwork, not the final irrep encoder. | [`731aead`](https://github.com/warrenzamudio/Reynolds-QSR/commit/731aead79a19132e9d26eb5f3453359adbbdcff7) |
| **6-14 Oct 2025** | Evaluation criteria, boundary analysis, equivariance/invariance errors, fundamental-zone handling, and Reynolds-QSR experiments were specified. The paper outline still described Reynolds symmetrization of neural-network layers. | U.G. led several evaluation/boundary tasks; W.Z. retained the invariant-network error and orientation-plot checks; paper framing was collective. | The active formulation remained a Reynolds-wrapped quaternion SR network. | [Running notes][running-notes] |
| **19-22 Oct 2025** | The repository was reorganized into a working IN718 x4 training/evaluation stack with symmetry arrays, tests, configurations, visualizations and repository documentation. | W.Z. | Established the common experimental codebase used by subsequent branches. | [`e4f81c6`](https://github.com/warrenzamudio/Reynolds-QSR/commit/e4f81c68aac066a8ee0dffe4bbea87c3974bba97), [`d2d4225`](https://github.com/warrenzamudio/Reynolds-QSR/commit/d2d4225170b95f7cfe00c80f54465a80f1100190), [`b7cac80`](https://github.com/warrenzamudio/Reynolds-QSR/commit/b7cac8025ddea92c38ec53e8bdd0e64c15932d8d), [`7b9e3d3`](https://github.com/warrenzamudio/Reynolds-QSR/commit/7b9e3d3a6c5997590904e92a07cf09d4cf98ed63) |
| **2-4 Nov 2025** | Reynolds-QSR training was made operational, followed by residual variants, four-block DDP training, reproducibility controls, and improved visualization. | U.G. | Produced a running baseline and training infrastructure, still on the earlier Reynolds network. | [`8ac03d8`](https://github.com/warrenzamudio/Reynolds-QSR/commit/8ac03d8763377599905943c735830ef9bf7f4f80), [`303c3be`](https://github.com/warrenzamudio/Reynolds-QSR/commit/303c3be8a47af5e9e347754ac5f0f9c8be088387), [`eaeb309`](https://github.com/warrenzamudio/Reynolds-QSR/commit/eaeb30984f27480f2304aa55506f4000a377ae6c) |
| **5 Nov 2025** | Scripts were added to identify and quantify problematic grains. | J.G. | Adds problem-characterization analysis alongside the model work. | [`889e545`](https://github.com/warrenzamudio/Reynolds-QSR/commit/889e545773e9166a6fe0dfd7adb0b4b12ed4c2c6) |
| **7-13 Nov 2025** | The group tested trained-layer equivariance, quaternion channel grouping, residual placement, positive kernels, and feature-space probing. | U.G. and W.Z.; the 7 November notes assign trained-model equivariance testing and quaternion-group checks across the pair. | Diagnosed limitations of the quaternion/Reynolds architecture. | [Running notes][running-notes] |
| **4 Dec 2025** | Rodrigues fundamental-zone analysis was added for the three-dimensional grain problem. | J.G. | Extends the orientation-space and problem-characterization work. | [`3e9d41d`](https://github.com/warrenzamudio/Reynolds-QSR/commit/3e9d41d914c4377d41819c52cd403ecc16ee1317) |
| **5 Dec 2025** | U.G. began a detailed, timestamped study of Tensor Field Networks, irreps, Wigner-D matrices, Clebsch-Gordan products, spherical harmonics, and e3nn. | **(AI-support)** U.G. supplied an external TFN passage and requested a step-by-step explanation; Gemini generated the explanation. | First supplied timestamped record of U.G.'s move toward irrep feature-space reasoning, not an origin claim for the underlying mathematics. | [TFN and feature-SR record, turns 1-2](https://share.gemini.google/dH8XGmyuDTrO) |
| **18-20 Dec 2025** | U.G. applied the TFN formalism to the existing Reynolds-wrapped quaternion network. He asked how the Reynolds projector acts at each degree, identified the existing projector as a pixel-level feature extractor that still needed to learn EBSD spatial structure, and requested an explicit `l=4` symmetry representation with directional message passing and a complete working implementation. | **(AI-support)** U.G. supplied the existing W.Z.-authored model, questions, physical requirements and requested architecture; Gemini generated explanations and successive draft implementations. | Earliest supplied timestamped record of U.G. directing the transition from Reynolds-wrapped quaternion layers toward explicit Wigner-D/irrep orientation features coupled to spatial processing. The discussion was exploratory and referred to 48 cubic operations; the final implementation uses the 24 proper rotations of `O`. | [December record, turns 12-13, 20 and 26-40](https://share.gemini.google/vcGgGfRIAC0s) |
| **21-22 Dec 2025** | The discussion reached the seeded construction `F_l(R)=D^l(R)s_l`. U.G. challenged the use of arbitrary Wigner-D columns, required a separate encoder test and symmetry-aware quaternion reconstruction, requested a non-learned feature round trip, supplied the evolving code, and reported numerical failures and training logs. | **(AI-support)** Gemini first drafted the named cubic-seed construction, hand-written seed coordinates and substantial code blocks in response to U.G.'s questions. U.G. set the validation criteria, ran the code, reported results and directed revisions. Claude suggestions were explicitly introduced by U.G. during debugging. The hand-written December coordinates were exploratory and are not treated here as validated seeds. | Establishes that an AI-supported seeded invariant-feature prototype and its reconstruction tests were active in U.G.'s workspace before the 15 January Git commit. It does not establish that U.G. hand-authored the generated blocks, that the December draft contained the final automatic seed calculation, or that it was already a working final encoder. | [December record, turns 45-73](https://share.gemini.google/vcGgGfRIAC0s) |
| **27 Dec 2025-8 Jan 2026** | U.G. continued the architectural comparison of `o3.Linear` and tensor-product layers. On 8 January he submitted a long single-turn compilation of the preceding TFN discussion for review. | **(AI-support)** U.G. supplied the follow-up question and compiled transcript; Gemini answered. | The 8 January share preserves the state of the discussion but is derivative of the December exchange, so it is not counted as a separate conception or implementation milestone. | [December record, turn 74](https://share.gemini.google/vcGgGfRIAC0s); [8 January compiled record, turn 1](https://share.gemini.google/hebJucdiiZNP) |
| **10-14 Jan 2026** | Joint notes identify trivial upsampling as a failure mode and explicitly compare Reynolds inside trainable layers with Reynolds-derived irrep features. FCC `l=4` and `l=6` features and a follow-up decoder were discussed. | N.B., W.Z. and U.G. attended the 10 January discussion; the 14 January notes assign symmetry/IPF checks to W.Z. and the follow-up decoder to U.G. | Marks the documented group transition from layer wrapping to an invariant feature representation. | [Running notes][running-notes] |
| **15 Jan 2026** | An FCC e3nn branch added code that forms the Reynolds projector from the cubic group and extracts its eigenvalue-one `l=4/l=6` seed vectors, together with a `D^l(R)s_l` encoder, encoder/decoder experiments, invariance tests, and an FCC e3nn SR model. | W.Z. committed the branch and is credited with the earliest located source-controlled automatic seed calculator and reproducible encoder/decoder validation. U.G.'s December record already contains the seeded formulation, fixed FCC seed code and large exact encoder/decoder blocks **(AI-support)**. No AI use by W.Z. is inferred from this overlap. | This is a repository and validation milestone, not the conception of the seeded invariant-feature formulation. It is the earliest located Git commit containing automatic group-derived FCC seed construction, while U.G.'s documented conception and executable seeded prototype predate it. Some models remained exploratory and were not the final architecture. | [`ec703af`](https://github.com/warrenzamudio/Reynolds-QSR/commit/ec703af0f513a5c614254f829d8942e7f74ed3dd) (W.Z., 15 January 2026) on `reynolds_qsrnet_wz`; authenticated access and the branch reference were verified on 3 August 2026. |
| **20-22 Jan 2026** | The pair discussed reconstructing symmetry-equivalent orientations, physically admissible outputs, learned distance/gating on orientation features, and convolution of `l=4/l=6` features without mixing across grain boundaries. | Joint W.Z./U.G. meetings. W.Z. also committed scalar-order and IPF convention cleanup on 20 January. | Supplies the shared problem formulation linking invariant features to boundary-aware SR. | [Running notes][running-notes]; [`c404d90`](https://github.com/warrenzamudio/Reynolds-QSR/commit/c404d9039e610ce01268f39590039daf970e6b1e) |
| **23-24 Jan 2026** | U.G.'s timestamped Gemini work progressed from an FCC invariant feature plus reference interaction, through deterministic decoding failures, to an explicit 4x4 feature-space SR design with equivariant convolutions, upsampling and boundary preservation. U.G. rejected incorrect irrep resizing, required exact axis/angle treatment, requested long-range symmetry-allowed interactions and identified missing upsampling. Code pasted in his 23 January prompt used the same approximate `s4/s6` values already present in W.Z.'s 15 January commit; the chat does not establish how those values entered U.G.'s working code. | **(AI-support)** U.G. supplied the design questions, physical constraints, run outputs, failures and requested corrections; Gemini generated most of the successive code drafts. Several Gemini drafts were pasted back by U.G. for analysis and are not treated as manually authored user code. | Contemporaneous record of U.G. directing, testing and integrating the feature-space SR formulation, not evidence of sole manual line authorship or an independent numerical seed derivation. | [TFN and feature-SR record, turns 4-30](https://share.gemini.google/dH8XGmyuDTrO) |
| **24-25 Jan 2026** | Output-backed e3nn experiments were committed: FCC feature production, deterministic and learned decoders, feature-space SR, strict/non-strict equivariance tests, checkpoints, and IPF results. The model files used fixed approximate `s4/s6` coefficients. The snapshot also contains an automatic seed calculator, but that file is a small extension of the calculator already present in W.Z.'s 15 January commit; two companion seed-analysis files are identical between the commits. Output-directory names in the snapshot encode runs beginning on 24 January, but those names are not independent filesystem timestamps. | **(AI-support)** U.G. committed and ran the feature-space SR experiments using prototype code developed through the documented Gemini discussions. The automatic seed-calculator source is credited to the earlier W.Z. commit on the available evidence. | First supplied repository snapshot with generated outputs from the feature-space SR experiments; not a separate origin point for the automatic seed calculation. | [`120e64b`](https://github.com/warrenzamudio/Reynolds-QSR/commit/120e64bfd716bd77945556f0734f199ee77a242c) |
| **26 Jan 2026** | An Equiformer variant was tested as an alternative feature-space SR path. | U.G. | An exploratory branch; it was not retained as the final architecture. | [`37e0461`](https://github.com/warrenzamudio/Reynolds-QSR/commit/37e0461c12cc499bdc318e7737ad63fbdde1d017) |
| **27 Jan 2026** | A meeting with S.D. reviewed invariant versus equivariant outputs for crystal SR. The working abstract still described a quaternion backbone with a Reynolds projection layer. | S.D., U.G. and W.Z. | Shows that the manuscript narrative still reflected the earlier formulation while the irrep branches were being developed. | [Running notes][running-notes] |
| **28-29 Jan 2026** | U.G. rebuilt the system block by block; the 28 January record states that feature mixing produced correct IPF maps, followed by pixel-shuffle experiments. W.Z. separately added an e3nn SR/decoder branch and FCC invariant tests on 29 January. | Parallel U.G. and W.Z. branches. | Establishes parallel refinement rather than a single linear implementation handoff. | [`854b5e8`](https://github.com/warrenzamudio/Reynolds-QSR/commit/854b5e8f892d8537833b964aeef21bf9a46bc3e8), [`e3047f9`](https://github.com/warrenzamudio/Reynolds-QSR/commit/e3047f9a72232e183ef74d35420a6ea3d91bc914), [`8fedef9`](https://github.com/warrenzamudio/Reynolds-QSR/commit/8fedef9f79bdc08e6a0a0b640fd3fb9423f0defa) |
| **6 Feb 2026** | A larger e3nn SR/equivariant implementation, training script, tutorial, conversion tooling, and result panels were integrated. | W.Z. | Expanded and cleaned the irrep/e3nn implementation path. | [`0964da1`](https://github.com/warrenzamudio/Reynolds-QSR/commit/0964da1ab40be2b740df758a45e05e677728b48c) |
| **17-18 Feb 2026** | The meeting defined staged encoder-decoder, convolution, pixel-shuffle, and transpose-convolution tests. U.G. committed transpose-convolution upsampling and a clean e3nn SR branch; W.Z. committed a reorganized invariant SR/autoencoder and training stack. | Parallel U.G. and W.Z. implementation. | Converts the January prototype into testable model stages. | [Running notes][running-notes]; [`e668ff6`](https://github.com/warrenzamudio/Reynolds-QSR/commit/e668ff660705cf0cca6da317f3c08a95763e47dc), [`41911ce`](https://github.com/warrenzamudio/Reynolds-QSR/commit/41911ce86b9a46e9ba717bb30a89f88302b6a9bc), [`8ace2b0`](https://github.com/warrenzamudio/Reynolds-QSR/commit/8ace2b0a157932d47faeea3dd38ac5fbc88277d1) |
| **19-27 Feb 2026** | The decoder's high-tail errors and orientation conventions were diagnosed. W.Z. added decoder distillation, symmetry tests, convention diagnostics and MTEX/FZ notebooks. U.G. fixed conventions/IPF, obtained working e3nn SR runs, and added boundary-focused convolution/attention variants. | Work split across both authors and branches. | Resolves the encoder-decoder and active/passive convention issues needed for meaningful SR evaluation. | [Running notes][running-notes]; [`e395bb4`](https://github.com/warrenzamudio/Reynolds-QSR/commit/e395bb4c8a3953d5eef9952c11c2c82ea892ad7a), [`a48f403`](https://github.com/warrenzamudio/Reynolds-QSR/commit/a48f4039bc61196e297a8abf28c5a47ba566b609), [`1f21a08`](https://github.com/warrenzamudio/Reynolds-QSR/commit/1f21a08865bea78aa403a765377fc72bd2ca6e19), [`591f134`](https://github.com/warrenzamudio/Reynolds-QSR/commit/591f1341bf37daf48587f216e06de020945b1c66), [`a41289c`](https://github.com/warrenzamudio/Reynolds-QSR/commit/a41289c062fe7e40620c5857c07f6390ab2a79f3) |
| **2-4 Mar 2026** | Meeting actions explicitly split mathematical and implementation work. W.Z.'s list included `l=4/l=6` formulation, truncation, injectivity, character tables, HCP, conventions and decoder work. U.G.'s list included datasets, seeds, training, gating, metrics and intermediate maps. U.G. committed working SR models with smooth maps and boundary gradients. | W.Z. and U.G., with recorded task division. | Strong contemporaneous evidence for complementary mathematical and model-development roles. | [Running notes][running-notes]; [`a6416d8`](https://github.com/warrenzamudio/Reynolds-QSR/commit/a6416d81b3815452ca616e863cf2e963daff7b68), [`bae7eaf`](https://github.com/warrenzamudio/Reynolds-QSR/commit/bae7eaf6503072c1df75211ea22e35f74f3ba459) |
| **13 Mar 2026** | Two branches advanced in parallel. U.G. added boundary-conditioned FCC/HCP models and irrep-energy analysis. W.Z. added cubic invariant/harmonic analysis, `l`-set symmetry evaluation, boundary-aware SR variants, and broad verification tooling. The meeting also recorded a D6 mismatch between MTEX and orix. | U.G. and W.Z. | Establishes the FCC-to-HCP extension and motivates the subsequent convention and local-metric work. | [`f58b56f`](https://github.com/warrenzamudio/Reynolds-QSR/commit/f58b56f6aa2405b9a9be07edd6874dfff91ab7c0), [`21465b6`](https://github.com/warrenzamudio/Reynolds-QSR/commit/21465b6439b3f859989a8421af32c182d531fdf8), [running notes][running-notes] |
| **15-19 Mar 2026** | W.Z. proposed and developed the Cartesian rank-tensor path for selecting FCC/HCP invariant features. The resulting `LocalIsoCrystalEmbedding` used FCC rank 4 and HCP ranks 2 and 6, fixed local-isometry coefficients, Jacobian tests, HCP symmetry code, lookup-table decoding, and convention/decoder fixes. | **Conclusion:** W.Z. proposed and developed the intermediate tensor-product locally isometric encoder. | **Not used in the final paper:** this construction is mathematically important, but it was replaced by U.G.'s direct Reynolds projector basis and per-block calibration. | [`311a92a`](https://github.com/warrenzamudio/Reynolds-QSR/commit/311a92a7c531c479a113eb89c6710d770738a390), [`18362f9`](https://github.com/warrenzamudio/Reynolds-QSR/commit/18362f931d5344f74412e80e2ed60d558e2412e6), [`21f6327`](https://github.com/warrenzamudio/Reynolds-QSR/commit/21f632708e56f30e79464f42680a20b7e5e0ce52) |
| **18-20 Mar 2026** | Joint notes called for residual/equivariant checks, Clebsch-Gordan understanding, attention analysis and HCP tests. U.G. committed FCC/HCP experiments and a working HCP model search. | Joint discussion; U.G. experiment/model commits. | Brings the tensor embedding into practical FCC and HCP SR experiments. | [Running notes][running-notes]; [`3ddd57d`](https://github.com/warrenzamudio/Reynolds-QSR/commit/3ddd57dac4fb0d0ae09ce0337cbb06f15028071d), [`e0d7bdc`](https://github.com/warrenzamudio/Reynolds-QSR/commit/e0d7bdc9060f8952654911f1269a8c1732e81993) |
| **23-27 Mar 2026** | W.Z. explored masked attention, grain-boundary SDF models, boundary-gated HCP SR, and several fixed/learned decoder variants on a separate branch. | W.Z. | Intermediate boundary and decoder exploration; these variants were not the final router. | [`33c1067`](https://github.com/warrenzamudio/Reynolds-QSR/commit/33c1067b6f1b655a0cb9fd4bd60cb619dad1b2aa), [`4933135`](https://github.com/warrenzamudio/Reynolds-QSR/commit/49331352dae4174ac48f57e9ef726cbb27ca2ab7), [`2c3cac4`](https://github.com/warrenzamudio/Reynolds-QSR/commit/2c3cac495f7362243de2f318fd4971f42945890b) |
| **30 Mar-8 Apr 2026** | U.G. developed a grain-attention model, completed 4x1 analysis, and implemented a smaller network. | U.G. | Begins the architectural path that leads to OCRP/SG-SRAN. | [`8b0644d`](https://github.com/warrenzamudio/Reynolds-QSR/commit/8b0644d0bdbd0c68a1813cdf31f4e0f04ce04a26), [`68a7898`](https://github.com/warrenzamudio/Reynolds-QSR/commit/68a789883595daea652a057f2593f5b7ad0d571d), [`efd694a`](https://github.com/warrenzamudio/Reynolds-QSR/commit/efd694a4eeb713c7bd343af8defd2f4e091a6570) |
| **22-25 Apr 2026** | The first OCRP model produced correct boundaries but required interior refinement. Within two days U.G. committed working 4x1/4x4 OCRP variants, probes, tests, and subsequent refinement. | **Conclusion:** U.G. developed the OCRP routing mechanism and its working routed model line. | **Used in the final paper:** this is the first documented implementation of the routing architecture retained in SG-SRAN. | [`d063f93`](https://github.com/warrenzamudio/Reynolds-QSR/commit/d063f93bcd9617a1059cff753d8039de18e0b784), [`7b8ac33`](https://github.com/warrenzamudio/Reynolds-QSR/commit/7b8ac33834774ba372c4716653830b290de0ed31), [`8d73363`](https://github.com/warrenzamudio/Reynolds-QSR/commit/8d73363292de5d44a1675fede7745d0580ef6a2f) |
| **5 May 2026** | The last commit on the `Reynolds_4x1` branch was recorded. | U.G. | End of the second repository's principal OCRP development line; final work continues in SG-SRAN. | [`593135f`](https://github.com/warrenzamudio/Reynolds-QSR/commit/593135f2e28682c7e542134a82493ca173bbe0f0) |
| **13 May 2026** | Working OCRP models and direct-routing configurations were committed for IN718 and the HCP Ti-Al dataset. | **Conclusion:** U.G. developed the first documented working dual-crystal OCRP configurations. | **Used in the final paper:** the FCC/HCP routed architecture family, subsequently corrected to use the final direct Reynolds encoder. | [`251445d`](https://github.com/umang-garg21/SG-SRAN/commit/251445d944ca6492adf2715620c6d348ac328648) |
| **20 May 2026** | Anchorless OCRP models worked at both 4x1 and 4x4. | **Conclusion:** U.G. developed the anchorless OCRP/SG-SRAN architecture family. | **Used in the final paper:** the router without fixed anchors. | [`f514e99`](https://github.com/umang-garg21/SG-SRAN/commit/f514e99efd313a23f2de0264ae5e9195f0586cc0) |
| **26 May 2026** | A paper-oriented experiment set added 2x2, 4x4 and 8x8 FCC/HCP results, no-routing controls, residual/router ablations, and zero-shot evaluations. | U.G. | Consolidates the architecture and evaluation program used by the manuscript. | [`d15f599`](https://github.com/umang-garg21/SG-SRAN/commit/d15f599d92083cea1db7cccb28a53fc1cd0bc243) |
| **19-23 Jun 2026** | U.G. challenged the Cartesian rank-tensor path as a complete basis-selection rule after the Friday, 19 June collaborator meeting. U.G. then authored a 27-page irrep mathematics clarification, created on 22 June and reported as circulated to W.Z. and the other collaborators on 23 June. The guide proves that tensor-rank decomposition identifies possible SO(3) degrees but does not determine crystal-fixed multiplicities or a complete invariant basis. It derives that the earlier HCP `2 x 2e + 1 x 4e + 1 x 6e` map duplicated the one-dimensional `2e` fixed subspace and omitted one direction from the two-dimensional `6e` fixed subspace, and it argues for direct Reynolds projector construction instead. | The task tab records W.Z.'s mathematical-review points, HCP and convention questions, symmetry-testing cautions, and expectation that the FCC `2e` block should not affect performance. **Conclusion:** U.G. disproved the completeness of the tensor-rank rule for the retained HCP basis, developed and circulated the direct Reynolds formulation, and led its implementation and validation. | Establishes the decisive representation choice before final implementation. The earlier HCP map was invariant but was not the correct full basis: it was redundant in `2e` and incomplete in `6e`. **Used in the final paper:** U.G.'s corrected direct Reynolds FCC/HCP layouts, rather than the Cartesian tensor-selected encoder. | [Running notes][running-notes]; [23 June technical-guide record](./attribution_sources/2026-06-23_technical_guide.md); [Drive attachment](https://drive.google.com/file/d/1XHDyKvhFxkwMPqdKAujM1OFrMi-lJH0R/view?usp=sharing) |
| **29 Jun 2026** | The shared checkpoint records the core tasks as completed: the FCC `2e` ablation, earlier multi-seed evaluation, layer invariance, left/right action tests, additional baselines, the end-to-end walkthrough, HCP resolution through direct Reynolds, the isometry figure, and most listed manuscript corrections. It separately leaves direct-Reynolds seed runs and a smaller set of finishing tasks pending. | The notes and corresponding artifacts support crediting U.G. with carrying out and integrating this finalization work. W.Z.'s review comments and technical cautions in the same task tab are retained as contributions to defining and checking the work. The SG-SRAN code commit that day is U.G.'s. | Documents completion of the principal checks that justified the final representation and architecture, without treating the checkpoint as completion of every remaining paper task. | [Running notes][running-notes]; [`5c15381`](https://github.com/umang-garg21/SG-SRAN/commit/5c153812ca5938848364e77565c3e88e6c9fc865) |
| **1 Jul 2026** | U.G. emailed W.Z., S.D. and B.S.M. that the major blockers had been removed: the direct Reynolds mathematics and empirical demonstration, the FCC `2e` result, right-invariance/left-equivariance tests through the layers, five-seed learned baselines, and an end-to-end network walkthrough. The email invited collaborators to take up any remaining action items and stated that U.G. would continue the next steps. | U.G. is credited with the reported mathematical synthesis, implementation, experiments, tests, baselines, walkthrough and coordination. The work was subsequently committed with the direct Reynolds pipeline on 4 July. | Contemporaneous written summary connecting the shared task list to the artifacts and implementation used to finalize the paper. | [1 July progress email](./attribution_sources/2026-07-01_progress_email.md); [`fe10507`](https://github.com/umang-garg21/SG-SRAN/commit/fe10507ae63d71c6ea94d7a23cebba2bd2086a1b) |
| **4 Jul 2026** | The direct-Reynolds OCRP pipeline was committed: projector-basis construction, FCC/HCP diagnostics, seed sweeps, proof/walkthrough notebooks, current evaluation tooling, and an optional automatic per-block Jacobian calibration. The committed Cartesian-versus-Reynolds notebook numerically verifies the June HCP argument: the earlier tensor-selected `6e` seed occupies only one direction in a two-dimensional fixed subspace, while the two `2e` blocks occupy the same one-dimensional fixed subspace. | **Conclusion:** U.G. developed and implemented the final direct Reynolds encoder, numerically verified the HCP basis correction, and integrated it with OCRP. | **Used in the final paper:** direct Reynolds projector blocks with FCC `1 x 4e` (9 dimensions), HCP `1 x 2e + 1 x 4e + 2 x 6e` (40 dimensions), and automatic local-isometry calibration. | [`fe10507`](https://github.com/umang-garg21/SG-SRAN/commit/fe10507ae63d71c6ea94d7a23cebba2bd2086a1b); [`Cartesian_vs_Reynolds_Invariant_Irreps.ipynb`](../../ideas/Cartesian_vs_Reynolds_Invariant_Irreps.ipynb) |
| **10 Jul 2026** | Ti-6Al-4V metrics, phase-kernel tooling and expanded EBSD SR analyses were added. | U.G. | Extends final evaluation and HCP support. | [`3273f60`](https://github.com/umang-garg21/SG-SRAN/commit/3273f6058e43d841bf1732b2a8cb1ca5708b6d08), [`df5304e`](https://github.com/umang-garg21/SG-SRAN/commit/df5304ed40b9b9956dc76e56c052f99f9f8051a7) |
| **22 Jul 2026, 14:57-15:50 PDT** | The supplied manuscript snapshots move from one overall scale `alpha=sqrt(tr(J^T J)/3)` with residual HCP anisotropy to the per-block `beta_l` calibration already implemented on 4 July, which enforces the combined local metric. | **Conclusion:** U.G. developed the final per-block calibration and directed the paper correction and validation **(AI-support)**; Codex assisted with derivation, implementation review and document integration. W.Z. developed the earlier Cartesian local-isometry formulation. | **Used in the final paper:** the implemented locally isometric per-block calibration, not the earlier global scalar description or Cartesian tensor-selected encoder. | [14:57 snapshot][snapshot-1457], [15:36 snapshot][snapshot-1536], [15:50 snapshot][snapshot-1550]; [`fe10507`](https://github.com/umang-garg21/SG-SRAN/commit/fe10507ae63d71c6ea94d7a23cebba2bd2086a1b) |
| **23 Jul 2026** | The 4 July automatic calibrator was merged to `main`. A local derivation notebook and TeX note, whose current modification times are later that day, record its coefficients: FCC `beta_4=sqrt(3/20)=0.3872983346`; HCP `beta_2=0.1633674001`, `beta_4=0.1591435236`, and `beta_6=1/6`. The project site was then published. | **Conclusion:** U.G. developed, checked and committed the final calibration **(AI-support)**; Codex assisted with coefficient derivation, implementation verification and document integration. | **Used in the final paper:** these direct Reynolds per-block coefficients. The HCP `(beta_2,beta_4)` pair is the calibrator's minimum-norm choice satisfying the local-metric constraint; `beta_6` is fixed. | [`8780375`](https://github.com/umang-garg21/SG-SRAN/commit/87803755ea42a36a28e6c81ba322988fd363127f); [calibration notebook](../local_isometry_beta_calibration.ipynb); [derivation note](../local_isometry_beta_calibration.tex); [`dc6d4ef`](https://github.com/umang-garg21/SG-SRAN/commit/dc6d4ef7d5cd9e859a07ad9ce122a93f296b3d13) |
| **28 Jul 2026** | One retrospective Gemini conversation summarized the development history; the two supplied links are public snapshots of that same conversation. | **(AI-support)** U.G. requested the reconstruction; Gemini generated it from uploaded material and stated that it could not see the original timestamps. | Useful only as a later reconstruction. It contains stale or unsupported technical claims, including 48 FCC rotations, `l=4,l=6` as the final feature set and an asserted earlier data-augmentation starting point, so it is not used to date or attribute the original work. | [Earlier snapshot](https://share.gemini.google/TvjP3VJyf9TP), [later snapshot](https://share.gemini.google/hD5En2YpKdeR) |
| **30 Jul 2026** | Two contribution statements were circulated: a detailed role-specific version and a shorter equal-contribution version. B.S.M. preferred the shorter version but asked for a documented timeline that could be shared with S.D. | U.G. drafted the alternatives; B.S.M. responded. | Begins the formal contribution-resolution process. | [Supplied email record][email-record] |
| **2-3 Aug 2026** | The original December-January Gemini conversations were shared, the two repositories and documents were reconciled, and this chronology was assembled. | **(AI-support)** U.G. supplied the records and directed the reconciliation; Codex assisted with evidence comparison, verification and drafting. | Documentation milestone, not a new method-development milestone. | [December TFN and cubic-feature record](https://share.gemini.google/vcGgGfRIAC0s); [8 January compiled record](https://share.gemini.google/hebJucdiiZNP); [TFN and feature-SR record](https://share.gemini.google/dH8XGmyuDTrO); both repositories; [contribution draft][contribution-draft] |

## Final method used in the paper

**Used in the final paper:** (1) the frozen, per-block calibrated direct Reynolds encoder; (2) FCC `1 x 4e` or HCP `1 x 2e + 1 x 4e + 2 x 6e`; (3) trainable low-resolution feature refinement; (4) the anchorless local-slot proposal and routing upsampler; (5) material-specific high-resolution feature refinement after routing; and (6) the frozen dictionary-based quaternion decoder.

**Conclusion:** U.G. developed and integrated the final direct Reynolds encoder, corrected FCC/HCP representation, encoder-dictionary interface, OCRP/SG-SRAN routing architecture, experiments and paper implementation. W.Z. developed the earlier Reynolds-in-network formulation and intermediate Cartesian-tensor local-isometry construction, and contributed substantially to mathematical refinement, decoder development, HCP analysis, conventions and validation.

## Code provenance at the invariant-irrep transition

The December-January code was not produced by one person or through one
channel. The available record supports the following source map.

| Artifact or decision | Earliest located source | Later appearance | Supported attribution |
|---|---|---|---|
| Reynolds-wrapped quaternion SR baseline | W.Z.'s October 2025 `reynolds_qsr.py`; U.G. pasted the file with its W.Z. author header into the 19 December chat | Used as the starting model for the TFN discussion | W.Z. for the baseline implementation; U.G. did not present this file as newly written in the chat. |
| Applying degree-wise irreps, explicit cubic features, and spatial message passing to EBSD | **(AI-support)** U.G.'s 18-20 December questions and specifications, informed by the external TFN tutorial; Gemini proposed and elaborated the message-passing implementation | Successive Gemini drafts and later e3nn branches | U.G. for identifying the EBSD modeling gap, setting the physical constraints, evaluating the proposals and directing the application. Gemini was the supporting tool that generated explanations and draft code. The underlying TFN and representation theory are established methods, not an original claim by either author. |
| Seeded map `F_l(R)=D^l(R)s_l` and mirror reconstruction prototype | **(AI-support)** The earliest located project-specific statement is in Gemini's 21 December replies under U.G.'s direction; U.G. then supplied, ran, challenged, and revised the code on 21-22 December | Large exact blocks later appear in W.Z.'s 15 January `e3nn_ae.py` and U.G.'s 25 January snapshot | An AI-supported prototype directed and tested by U.G. It should not be described as manually written in full by U.G., as originating solely in W.Z.'s later commit, or as invention of the underlying representation theory. |
| Decoder-gradient and loss stabilization changes | **(AI-support)** Claude suggestions explicitly quoted by U.G. on 22 December, followed by Gemini revisions and U.G.'s runs | Incorporated into the evolving local scripts | AI-supported debugging directed and evaluated by U.G.; the tools are not research contributors or authors. |
| Automatic Reynolds-projector/eigendecomposition seed calculation | W.Z.'s 15 January `calc_l4_l6_seeds.py`; no substantial matching implementation occurs in the supplied pre-15-January chats | U.G.'s 25 January file is a small extension; two companion seed-analysis files are identical | W.Z. for the earliest located source-controlled automatic calculator. The record does not establish whether W.Z. wrote it without other tools. |
| Boundary and 4x4 feature-space SR prototypes | **(AI-support)** U.G.'s 23-24 January specifications, code review, reported failures, and requested corrections; Gemini generated most of the committed prototype blocks | U.G.'s 25 January snapshot contains the resulting code, checkpoints, logs, and images | U.G. for system requirements, integration, execution, diagnosis, and experimental evidence; Gemini was the supporting code-drafting tool. |

The exact-code comparison reinforces this map. After collapsing whitespace and
excluding short or separator-only lines, an 85-line contiguous block of
W.Z.'s 15 January `e3nn_ae.py` is already present in code supplied by U.G. on
22 December, including a 50-line block generated by Gemini on 21 December
**(AI-support)**. In
U.G.'s 25 January snapshot, all nontrivial normalized lines of `e3nn_GAN.py`
and `static_Encoder_decoder.py`, and most lines of the boundary and 4x4 SR
prototypes, have earlier exact matches in the supplied chats. These comparisons
establish continuity of code, not independent human authorship of each line.

### Reproducibility check of the early e3nn implementations

The early implementations were rerun on 3 August 2026 in the current `material`
environment with Codex assisting the test construction and evidence comparison
**(AI-support)**. The results separate executable local work from a validated
encoder, decoder and SR system. The batch invariance check is reproducible with
[`reproduce_early_e3nn_encoder.py`](./reproduce_early_e3nn_encoder.py):

| Record tested | Reproduced result | What the result establishes |
|---|---|---|
| Gemini's complete mirror script from 21 December, turn 52 **(AI-support)** | The script fails as supplied because it calls `o3.wigner_D` with a rotation matrix rather than Euler angles. Its hand-written seed coordinates also differ from the subsequently verified cubic seeds. | The chat dates the AI-generated proposal, but this version is not a reproducible working invariant encoder-decoder. |
| U.G.'s run logs from 22 December **(AI-support)** | The local `e3nn_Reynolds` scripts executed, produced finite nonzero latent features after revision, and propagated gradients through the encoder. Decoder training nevertheless remained at approximately 38--54 degrees in the reported runs; the later zero-loss output resulted from the discussed gradient shortcut and did not demonstrate reconstruction. | A local executable prototype existed before 15 January. The supplied logs do not establish a working end-to-end encoder-decoder or SR architecture at that date. |
| W.Z.'s exact 15 January invariant test and one-shot decoder from commit `ec703af` | The invariant test passes, with maximum deviations of `4.29e-5` for `l=4` and `8.50e-5` for `l=6`. One rerun of the spherical-sampling decoder recovered a symmetry-equivalent orientation with `0.0969` degrees error. | This is the earliest immutable supplied record that reproduces a working FCC invariant encoder and one-shot decoder. The single decoder run is a functionality check, not a population-level accuracy result. |
| U.G.'s 25 January archived invariant test from commit `120e64b` **(AI-support)** | The archived file is byte-identical to its 25 January Git blob and passes. A broader rerun over 256 random orientations and all 24 proper cubic symmetries tested 6,144 encodings; all deviations remained below `1e-4`, with maxima of `4.69e-5` for `l=4` and `9.21e-5` for `l=6`. | U.G.'s committed encoder snapshot is reproducibly invariant. Its test is semantically the same as the 15 January test, and functionality does not establish that this exact file existed locally before the earlier commit. |

The supplied chats therefore support three different milestones rather than one
unqualified "initial working architecture": U.G. had an executable local
prototype in December; W.Z.'s 15 January commit is the earliest immutable
working FCC encoder-decoder record; and U.G.'s 25 January snapshot is the
earliest supplied output-backed feature-space SR record. A timestamped pre-15
January copy of the corrected invariant test or the Gemini conversation that
generated it **(AI-support)** would be needed to move the immutable
working-encoder milestone earlier.

## What the combined record supports about conception and formulation

1. **The project has two technically distinct Reynolds stages.** The
   July-November 2025 work applied Reynolds projection to quaternion-network
   layers. The final July 2026 encoder instead constructs fixed invariant
   subspaces directly from Reynolds projectors and trains on their irrep
   features. The first stage motivated the symmetry problem but is not the
   architecture used in the paper.

2. **The seeded invariant-irrep transition predates the January repository
   record.** U.G.'s timestamped investigation begins on 5 December. From 18 to
   22 December, he connected the Reynolds projector to degree-wise irreps,
   requested `l=4` spatial processing, challenged arbitrary Wigner-D columns,
   and directed tests of the seeded map `D^l(R)s_l` and its orientation round
   trip. Gemini generated the initial explanatory text, seed-coordinate drafts,
   and code suggestions **(AI-support)**.
   W.Z.'s 15 January commit is the earliest located source-controlled automatic
   Reynolds-projector/eigendecomposition seed calculation. The related file in
   U.G.'s 24-25 January snapshot closely extends that earlier file, while the
   same snapshot is the earliest supplied output-backed feature-space SR
   record. The defensible account is therefore sequential and shared: U.G.'s
   documented problem formulation and directed prototype work came first;
   W.Z. subsequently recorded the automatic seed construction and a branch
   containing encoder experiments in Git; U.G. then ran and recorded the first
   supplied output-backed feature-space SR path using the evolving AI-supported
   code **(AI-support)**.

3. **U.G. challenged and replaced the Cartesian rank-tensor basis-selection
   rule.** U.G.'s 22 June guide proves that a symmetric tensor-rank
   decomposition lists possible SO(3) degrees but does not determine the
   crystal-fixed multiplicity or construct its basis. The earlier rank-2 plus
   rank-6 HCP map `2 x 2e + 1 x 4e + 1 x 6e` was a valid invariant map, but its
   two `2e` blocks represented the same one-dimensional fixed subspace and its
   single `6e` block spanned only one direction of a two-dimensional fixed
   subspace. It was therefore not the correct complete, nonredundant basis.
   U.G. circulated this irrep mathematics clarification to W.Z. and the other
   collaborators and argued for direct Reynolds projector construction. His 4
   July notebook then verified the subspace dimensions and alignments
   numerically, and his direct Reynolds implementation replaced that map with
   `1 x 2e + 1 x 4e + 2 x 6e`. **Used in the final paper:** the corrected
   40-dimensional HCP direct Reynolds basis.

4. **The intermediate local-isometry formulation is clearly documented.** W.Z.
   proposed and developed the Cartesian-tensor locally isometric FCC/HCP embedding and its
   tests in mid-March. U.G. later implemented the final direct-Reynolds
   projector, replaced the tensor-selected blocks, and finalized the per-block
   beta calibration in July **(AI-support)**. **Used in the final paper:** U.G.'s
   direct Reynolds per-block calibration. Both stages should be named if the
   contribution statement discusses local isometry.

5. **The routing architecture has a clear implementation line.** The OCRP
   boundary/interior model, working 4x1 and 4x4 variants, anchorless router,
   dual-crystal configurations, final direct-Reynolds integration, experiments,
   and paper-oriented analyses are documented in U.G.'s April-July commits.
   W.Z.'s March masked/SDF/boundary-gated branches are relevant intermediate
   explorations but are not the final OCRP router. **Used in the final paper:**
   U.G.'s anchorless routed upsampler and subsequent HR refinement.

6. **The safest contribution wording is role-specific and sequential.** The
   record supports crediting W.Z. for the initial Reynolds-in-layer proposal,
   the first located Git implementation of automatic FCC invariant-seed
   extraction, mathematical refinement, Cartesian-tensor local isometry,
   conventions, HCP/decoder work, and component validation. It supports
   crediting U.G. for the earliest supplied timestamped problem formulation
   leading from the wrapped network to irrep features and spatial processing,
   for directing and testing the seeded representation, and for the subsequent
   output-backed feature-space SR development, boundary-aware model progression,
   OCRP/anchorless routing architecture,
   final direct Reynolds encoder and per-block calibration, dual-crystal
   experiments, evaluation, and manuscript integration. The Gemini- and
   Claude-supported work **(AI-support)** forms part of U.G.'s documented research and
   development process because U.G. directed, tested and integrated it; the
   tools are not research contributors or authors. This attribution does not
   imply manual authorship of every generated line.

**Overall conclusion.** U.G. developed the earliest supplied timestamped
project-specific invariant-feature formulation and directed, ran and revised
its first documented seeded prototype **(AI-support)**. U.G. also developed
the routing architecture, disproved the completeness of the Cartesian
rank-tensor selection rule for the retained HCP basis, circulated the irrep
mathematics clarification, and developed the corrected direct Reynolds FCC/HCP
representation, per-block calibration, experiments and final integration used
in the paper. This challenge and replacement constitute a central formulation
contribution because the final encoder follows U.G.'s direct Reynolds choice,
not the intermediate Cartesian tensor-selected representation.
W.Z. developed the earlier Reynolds-in-layer formulation, committed the
earliest located source-controlled automatic FCC seed extraction and
reproducible encoder/decoder validation, and proposed and developed the intermediate
Cartesian-tensor local-isometry formulation. W.Z. also contributed
substantially to the mathematics, decoder, HCP analysis, conventions and
validation.

## Roles without a dateable milestone

Both the [contribution draft][contribution-draft] and the alternatives in the
[30 July email][email-record] assign M.P.E. the EBSD
data acquisition/provision, experimental-design input, and manuscript review;
S.D. data-interpretation guidance and manuscript review; T.M.P. materials
characterization and EBSD guidance and manuscript review; and B.S.M. overall
supervision and manuscript guidance/editing. The supplied records do not attach
specific dates or repository commits to those continuing roles, so they are
preserved here rather than assigned an artificial table date. The running notes
also document recurring project discussions with N.B. and problem-analysis work
with J.G.; this chronology does not decide authorship-list status.

## Evidentiary limits

- Git commit authorship is strong evidence for repository milestones but does
  not by itself prove sole intellectual origin or sole authorship of every line.
- Several January-March commits exist on parallel branches. Commit dates are
  therefore reported without implying that one branch directly descended from
  another.
- The 15 and 25 January commits have separate parent histories, but their seed
  utilities overlap. `compute_fcc_seeds.py` and
  `visualize_fcc_invariance.py` are identical, while the later
  `calc_l4_l6_seeds.py` extends the earlier file by 9 insertions and 3 deletions
  to scan additional degrees. This establishes code continuity; without a
  server-side transfer record, it does not establish how the files moved
  between working branches.
- The running-notes dates and task assignments are informative, but their edit
  history should be exported if an immutable record is required.
- The Friday 19 June meeting and its position immediately before creation of the
  `Tasks to finalize paper` tab are reported by U.G. The current Google Docs
  export confirms the tab contents and its 29 June checkpoint, but does not
  expose tab-creation time or revision history.
- The linked technical-guide PDF identifies U.G. as author and records a 22 June
  creation time. U.G. reports sending it to the collaborators on 23 June; the
  supplied Drive file does not contain the original email header. The 1 July
  email header and text are likewise preserved from U.G.'s supplied copy rather
  than an independently exported `.eml` record.
- The Gemini shares preserve underlying turn times but were made public later
  **(AI-support)**.
  The `dH8XGmyuDTrO` and `BySxeJwUeIqy` links resolve to byte-for-byte identical
  conversation-turn records and are counted once. The 8 January share is a
  single user turn containing a compiled copy of earlier discussion, not an
  independent sequence of 8 January discoveries.
- The `TvjP3VJyf9TP` and `hD5En2YpKdeR` links are snapshots of the same 28 July
  retrospective conversation **(AI-support)**. Its generated chronology is not primary evidence
  and is used only to identify the later documentation request.
- The December Gemini record **(AI-support)** proves that the seeded representation and its
  validation were under active development before 15 January. It does not prove
  that the first hand-written seed coordinates were correct, that the December
  draft was already a working final implementation, or that U.G. independently
  authored text generated by Gemini.
- The July retrospective Gemini shares **(AI-support)** contain technical errors
  relative to the final implementation and are not primary evidence for earlier
  events.
- The supplied July Codex session is an AI-supported development record
  **(AI-support)**.
  It supports U.G.'s direction, testing, integration and Git milestones, but not
  a claim that U.G. manually authored every generated derivation or code edit.
- The filesystem does not expose creation times for the local calibration files.
  Their current modification times are 23 July 2026 17:57 PDT for the notebook
  and 18:00 PDT for the TeX note, after the 17:27 PDT public merge. This dates
  the current local versions, not their original creation.
- The local calibration notebook, derivation note and manuscript snapshots are
  outside Git. Their SHA-256 hashes on 3 August 2026 are: notebook
  `6ec6e0b41b596a0a705d6b68cb5c7b86a695a9a368e334741a78da7815bd43b4`,
  TeX note `fdc26751554cc5fd531dba4e6f7f4c73501cb6f70a5fa39ec4a79c814e9be2a3`,
  14:57 snapshot `d24a1a6f8de61711a1f11ecd37a9be61cd3209d6c094db49ae03918af2b6f4bd`,
  15:36 snapshot `dd5f5c04fde4d44527ca4ea2730098489a7676541ac3608b38283cf0f7d76a8c`,
  and 15:50 snapshot `4a1dd775c28182076bcd942b7a72394bdf1f21adb4d7ab2c613c4028f294e59e`.
  They should be archived in an access-controlled record before this chronology
  is used as a formal reproducibility package.
- The text exports used for the shared notes and contribution draft had SHA-256
  hashes `746edc1fee15ec986ca1b83c63265f3edb2e9ca85965cb788ec71e276f8df6ee`
  and `d7abc8eac4282cde7f5057f4cf2492d7e80a461323a76401fc205d4e43195c2f`,
  respectively, on 3 August 2026. The supplied email attachment had hash
  `a2d032567373874a5c6d3de0d2536c0246c43d5529ebcde6481e64a9b508ce36`.

[running-notes]: https://docs.google.com/document/d/11-CttCktnxebuAV4bcrF0g1grkEcAWxDYgHIqiFKjGA/edit?usp=sharing
[contribution-draft]: https://docs.google.com/document/d/179wEP4XjbuAsOFqUyLTQiKst8NBlNnW07Vsm9qf7JpI/edit?usp=sharing
[email-record]: /data/home/umang/.codex/attachments/21f02aa0-ce06-44eb-bded-7ed8c84cd036/pasted-text.txt
[snapshot-1457]: /data/home/umang/.codex/attachments/6c589918-b4c3-427b-9fd7-6e15958b9c2c/pasted-text.txt
[snapshot-1536]: /data/home/umang/.codex/attachments/90f1a459-a010-4be1-b80b-73026819383a/pasted-text.txt
[snapshot-1550]: /data/home/umang/.codex/attachments/c282a49a-379c-4701-a6d5-9810786de0d3/pasted-text.txt
