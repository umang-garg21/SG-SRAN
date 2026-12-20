# Large-scale microstructure analytics

Material behavior begins with microstructure: the three-dimensional arrangement of grains, crystal orientations, phases, boundaries, and defects that controls how a component deforms and fails. Our interdisciplinary UCSB team combines advanced materials characterization, mechanics, computer vision, and the BisQue data platform to make these complex measurements easier to acquire, share, analyze, and interpret. The projects below trace that effort from physics-guided image reconstruction and an open 3D dataset to compact symmetry-aware learning and ongoing topology-based tools for connecting microstructure to stress, slip, and crack evolution.

## Q-RBSA: high-resolution 3D EBSD from sparse sections

**Past project (2023).** Three-dimensional electron backscatter diffraction (EBSD) reveals how crystal orientations vary through a material, but repeatedly mapping every serial section is often the rate-limiting step. Q-RBSA addresses that bottleneck by predicting the missing orientation planes between sparsely measured sections. Quaternion-valued convolutions learn local relationships in orientation space, while self-attention captures longer-range correlations across the microstructure; the predicted planes are then assembled into a dense 3D EBSD volume. The work offers a route to larger or more finely sampled experiments without treating crystallographic measurements as ordinary RGB images. A BisQue inference module also made the workflow accessible through a browser. The project was enabled by collaboration across computer vision, 3D materials characterization, solid mechanics, and scientific data infrastructure.

![Q-RBSA pipeline for reconstructing dense 3D EBSD volumes from sparse sections.](figures/01_qrbsa_3d_ebsd_pipeline.jpg)

*Q-RBSA takes sparsely sectioned 2D EBSD planes, predicts intermediate high-resolution orientation maps with a quaternion residual-block self-attention network, and assembles them into a dense 3D EBSD volume.*

## An open 3D titanium microstructure dataset for physics-based learning

**Past project (2023).** High-quality three-dimensional microstructure data are expensive to collect and remain scarce for machine-learning research. This project released an experimental Ti-6Al-4V volume acquired with TriBeam serial sectioning and EBSD, containing 8,893 grains at 0.6 µm in-plane and 1 µm sectioning resolution. The release includes DREAM.3D/HDF5 data, crystallographic orientations, grain labels, processing information, and a browser-based BisQue visualization path. A companion primer explains the material-specific representations and physical constraints needed to build useful generative models. The dataset lowers the barrier for researchers who want to study realistic synthetic microstructures, uncertainty, or rare events without first reproducing a major characterization campaign. It also shows the value of combining materials expertise with open data infrastructure so that complex 3D measurements are findable, inspectable, and reusable.

![Ti-6Al-4V microstructure data-collection pipeline.](figures/02_titanium_3d_collection_pipeline.png)

*The dataset paper's primary overview follows Ti-6Al-4V from laser serial sectioning and Kikuchi diffraction patterns through indexing into voxelwise crystal orientations and an inverse-pole-figure-colored 3D volume.*

## SG-SRAN: compact, symmetry-aware EBSD super-resolution

**Recent project (2026).** SG-SRAN advances EBSD super-resolution by learning in a latent space that respects crystal symmetry. A frozen, locally isometric encoder maps symmetry-equivalent orientations to the same representation, while a feature-consistent local support prevents information from being mixed across grain boundaries. A dictionary-based decoder then returns valid crystal orientations. Across face-centered-cubic and hexagonal close-packed benchmarks, the method matches 15–16-million-parameter backbones with only 27–49 thousand trainable parameters, while achieving the lowest p68 errors and highest inverse-pole-figure fidelity in the reported comparisons and transferring to alloys not seen during training. The result is both scientifically grounded and lightweight enough for practical deployment. Its BisQue integration makes high-quality orientation reconstruction accessible through a browser and extends a collaboration spanning computer vision, materials characterization, mechanics, and scientific data infrastructure.

![SG-SRAN invariant-latent super-resolution pipeline and routed upsampler.](figures/03_sgsran_pipeline.webp)

*The SG-SRAN project page's lead figure shows the full pipeline from invariant encoding through routed upsampling and dictionary decoding, together with the local feature-cluster and slot-proposal mechanism used to assign each high-resolution subpixel.*

![Ti-6Al-4V IPF-Z comparison of SG-SRAN with deterministic and learned super-resolution methods.](figures/03_sgsran_all_methods_ti6al4v.png)

*Ti-6Al-4V IPF-Z maps compare the low-resolution input, deterministic interpolation and learned baselines with SG-SRAN and the high-resolution target across four held-out tests. The common HCP color key and spatial extent make differences in grain interiors and boundaries directly visible.*

## Reeb atlases for interpretable 3D microstructure analytics

**Ongoing project.** Our current work is developing an interpretable bridge from complex 3D microstructures to deformation and failure mechanisms. Rather than compressing an entire volume into a few global statistics, we construct physically meaningful fields—such as defect proximity, slip response, local misorientation, and distance to a free surface—and summarize how connected regions appear, merge, and split using Reeb graphs. An atlas of graphs can expose persistent structures, bottlenecks, bridges, anisotropy, and cross-field motifs, while exact back-mapping connects every graph feature to a real location in the specimen. The goal is to help researchers identify and compare candidate regions for stress or slip localization, crack initiation, and crack-growth pathways across processing conditions. A planned interactive loop will let scientists propose microstructural changes, generate candidates, and audit them using topology, crystal-plasticity finite-element analysis, and experiments. This collaboration joins 3D microscopy, mechanics, topology, learning, and data infrastructure around an interpretable alternative to black-box voxel prediction.

![Workflow from 3D microscopy through physical fields and a Reeb atlas to mechanism insight.](figures/04_reeb_atlas_workflow.png)

*Proposed architecture for diagnosis, prediction, and intervention: serial EBSD sections form a registered 3D orientation volume and shared physical complex; volume- and boundary-conditioned Reeb graphs retain exact spatial back-mapping and close the loop through CPFE, HR-DIC, and experiments.*

