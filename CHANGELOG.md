# Changelog

All notable changes to `momo-torch` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.1] - Unreleased

List both authors together and update the package contact. No model or API changes.

## [0.1.0]

Initial research baseline release of `momo-torch` (import name `momo`), extracted from [simcbctgenerator](https://github.com/openvoxelmed/simcbctgenerator).

### Added

- Composable PyTorch motion primitives: `MotionModel`, `DirectionalMotion`, `CompositeMotion`, `WeightedMotion`, and `Periodic`.
- Shared PyTorch anatomy preprocessing (`momo.anatomy`) and heuristic motion builders (`momo.heuristics`): `thorax_motion`, `abdomen_motion`, `pelvis_motion`, `thorax_fields`, `pelvis_fields`, `pelvis_anatomy`, `ThoraxParameters`, and `PelvisParameters`.
- Differentiable anatomy-conditioned motion models (`momo.differentiable` and top-level `momo`):
  - `DifferentiableThoraxAbdomenMotion`, `FixedMotionGeometry`, and `MotionModelInitialValues` (with optional heart/abdomen terms and learnable lung sliding).
  - `DifferentiablePelvisMotion`, `FixedPelvisMotionGeometry`, and `PelvisMotionInitialValues`.
- Differentiable world/LPS displacement field operations: `warp_volume`, `invert_displacement`, `compose_displacements`, `jacobian_determinant`, `smoothness_energy`, and `bending_energy`.
- Patient displacement-field fitting, loss/region helpers, and checkpointing: `fit_patient_motion`, `motion_loss`, `anatomical_region_masks`, `MotionFitConfig`, `MotionFitResult`, `MotionLossWeights`, `save_motion_checkpoint`, and `load_motion_checkpoint`.
- Optional SimpleITK preprocessing extra (`momo-torch[sitk]`): `preprocess_fixed_geometry` and `preprocess_pelvis_geometry`.
- Packaging and CI/release workflows: PEP 639 SPDX license metadata (`Apache-2.0`), PyPI project URLs, Python `>=3.11` support, CPU CI matrix (Python 3.11–3.13), and PyPI Trusted Publishing workflow.

### Notes

- Version `0.1.0` is a lightweight research baseline for controlled respiratory motion in CBCT simulation and inverse problems. The pelvic model uses a single periodic deformation driven by a surrogate mask, and the models do not establish patient-specific physiological accuracy.

[0.1.0]: https://github.com/openvoxelmed/momo-torch/releases/tag/v0.1.0
