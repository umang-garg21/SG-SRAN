# Reeb atlases for interpretable 3D microstructure analytics

**Ongoing project.** Our current work is developing an interpretable bridge from complex 3D microstructures to deformation and failure mechanisms. Rather than compressing an entire volume into a few global statistics, we construct physically meaningful fields—such as defect proximity, slip response, local misorientation, and distance to a free surface—and summarize how connected regions appear, merge, and split using Reeb graphs. An atlas of graphs can expose persistent structures, bottlenecks, bridges, anisotropy, and cross-field motifs, while exact back-mapping connects every graph feature to a real location in the specimen. The goal is to help researchers identify and compare candidate regions for stress or slip localization, crack initiation, and crack-growth pathways across processing conditions. A planned interactive loop will let scientists propose microstructural changes, generate candidates, and audit them using topology, crystal-plasticity finite-element analysis, and experiments. This collaboration joins 3D microscopy, mechanics, topology, learning, and data infrastructure around an interpretable alternative to black-box voxel prediction.

**Image:** `figures/04_reeb_atlas_workflow.png`

**Caption:** Proposed architecture for diagnosis, prediction, and intervention: serial EBSD sections form a registered 3D orientation volume and shared physical complex; volume- and boundary-conditioned Reeb graphs retain exact spatial back-mapping and close the loop through CPFE, HR-DIC, and experiments.

**Editorial note:** Keep this section labeled “Ongoing project.” The statements above describe research goals and a developing workflow, not completed validation results.

