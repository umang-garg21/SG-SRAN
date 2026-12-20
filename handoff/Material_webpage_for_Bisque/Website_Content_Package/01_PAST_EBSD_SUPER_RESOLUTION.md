# Q-RBSA: high-resolution 3D EBSD from sparse sections

**Past project (2023).** Three-dimensional electron backscatter diffraction (EBSD) reveals how crystal orientations vary through a material, but repeatedly mapping every serial section is often the rate-limiting step. Q-RBSA addresses that bottleneck by predicting the missing orientation planes between sparsely measured sections. Quaternion-valued convolutions learn local relationships in orientation space, while self-attention captures longer-range correlations across the microstructure; the predicted planes are then assembled into a dense 3D EBSD volume. The work offers a route to larger or more finely sampled experiments without treating crystallographic measurements as ordinary RGB images. A BisQue inference module also made the workflow accessible through a browser. The project was enabled by collaboration across computer vision, 3D materials characterization, solid mechanics, and scientific data infrastructure.

**Image:** `figures/01_qrbsa_3d_ebsd_pipeline.jpg`

**Caption:** Q-RBSA takes sparsely sectioned 2D EBSD planes, predicts intermediate high-resolution orientation maps with a quaternion residual-block self-attention network, and assembles them into a dense 3D EBSD volume.

**Links:** [Paper](https://arxiv.org/abs/2303.10722) · [Code and BisQue instructions](https://github.com/UCSB-VRL/Q-RBSA)

