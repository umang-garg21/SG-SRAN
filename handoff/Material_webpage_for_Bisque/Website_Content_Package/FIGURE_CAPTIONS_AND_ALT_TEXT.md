# Figure captions and accessibility text

## 1. Q-RBSA 3D EBSD reconstruction

**File:** `figures/01_qrbsa_3d_ebsd_pipeline.jpg`

**Caption:** Q-RBSA takes sparsely sectioned 2D EBSD planes, predicts intermediate high-resolution orientation maps with a quaternion residual-block self-attention network, and assembles them into a dense 3D EBSD volume.

**Alt text:** Three-panel Q-RBSA pipeline. Panel A shows electron-beam and EBSD-detector acquisition of serial sections from a three-dimensional specimen. Panel B shows sparsely sectioned 3D EBSD data entering a deep-learning framework and leaving as a denser high-resolution stack. Panel C expands the framework: sparse 2D EBSD sections pass through the Q-RBSA network, predicted orientation planes are assembled into a 3D volume, and the final output is shown as a colorful inverse-pole-figure rendering.

## 2. Open 3D titanium dataset

**File:** `figures/02_titanium_3d_collection_pipeline.png`

**Caption:** The dataset paper's primary overview follows Ti-6Al-4V from laser serial sectioning and Kikuchi diffraction patterns through indexing into voxelwise crystal orientations and an inverse-pole-figure-colored 3D volume.

**Alt text:** Left-to-right microstructure data-collection pipeline. A laser serially sections a Ti-6Al-4V specimen; an electron beam records a stack of Kikuchi diffraction patterns; indexing assigns a crystal orientation to every voxel; inverse-pole-figure mapping produces a colorful three-dimensional Ti-6Al-4V orientation volume labeled with its physical dimensions.

## 3. SG-SRAN

### Image 1 — architecture

**File:** `figures/03_sgsran_pipeline.webp`

**Caption:** The SG-SRAN project page's lead figure shows the full pipeline from invariant encoding through routed upsampling and dictionary decoding, together with the local feature-cluster and slot-proposal mechanism used to assign each high-resolution subpixel.

**Alt text:** Two-part SG-SRAN architecture. The upper panel transforms low-resolution EBSD maps through an invariant encoder, low-resolution convolution, routed upsampler, high-resolution refinement, and dictionary decoder to produce four-times upsampled orientation maps. The lower panel expands the upsampler: a local feature-distance cluster is packed into slots, proposal features and subpixel position embeddings enter a router, and the selected owner generates a high-resolution routed patch.

### Image 2 — all-method comparison

**File:** `figures/03_sgsran_all_methods_ti6al4v.png`

**Caption:** Ti-6Al-4V IPF-Z maps compare the low-resolution input, deterministic interpolation and learned baselines with SG-SRAN and the high-resolution target across four held-out tests. The common HCP color key and spatial extent make differences in grain interiors and boundaries directly visible.

**Alt text:** Four-row comparison of Ti-6Al-4V inverse-pole-figure maps labeled Test 0 through Test 3. Ten columns show the low-resolution input, Antidama interpolation, EDSR, HAN, RCAN, SAN, Q-RBSA, QEDSR, SG-SRAN, and the high-resolution target. Each method is shown at a common extent; a 50-micrometer scale bar appears with Test 0, and an HCP IPF-Z color key appears at right.

## 4. Reeb-atlas workflow

**File:** `figures/04_reeb_atlas_workflow.png`

**Caption:** Proposed architecture for diagnosis, prediction, and intervention. Serial EBSD sections are registered into a 3D orientation volume and a shared physical complex. Volume- and boundary-conditioned Reeb graphs retain exact spatial back-mapping, support mechanism localization, and close an auditable loop through CPFE, HR-DIC, and experimental verification.

**Alt text:** Detailed two-row architecture diagram. The first row begins with a stack of colorful serial EBSD sections and a reconstructed 3D IPF volume, followed by a shared physical complex containing grains, boundaries, orientations, defects, and surfaces. Two Reeb graphs summarize volume/load-conditioned fields and boundary-network connectivity; a highlighted branch maps back to a marked defect in the EBSD image. The row ends with localized stress, slip, and crack-path analysis verified by CPFE, HR-DIC, and experiments. The second row is a feedback loop linking scientist queries, process-conditioned generation, topological auditing, and prediction and verification.

