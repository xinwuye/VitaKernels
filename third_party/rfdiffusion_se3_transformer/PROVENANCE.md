# RFdiffusion SE(3)-Transformer source

This directory is a sanitized source extraction of
`env/SE3Transformer` from the official
[`RosettaCommons/RFdiffusion`](https://github.com/RosettaCommons/RFdiffusion)
repository at commit
`2d0c003df46b9db41d119321f15403dec3716cd9`.

Included source is limited to the neural model, basis and fiber code, and the
runtime utilities imported by the VitaKernels RFdiffusion tasks. Training,
data-loading, logging, CLI, image, and benchmark-script files are omitted. The
upstream `LICENSE` and `NOTICE` files are retained unchanged.

The package is installed as `se3-transformer==1.0.0`. RFdiffusion contains a
functional partial-fusion change relative to the older NVIDIA source, so this
extraction must not be replaced by an arbitrary package with the same version.
