# Differentiable pelvis motion

`DifferentiablePelvisMotion` provides the pelvis counterpart of the
thorax/abdomen model. It reuses the shared PyTorch pelvis anatomy preprocessing
in `momo.heuristics.pelvis_anatomy` (direction propagation, bowel surrogate,
and no-deformation regions), then optimizes continuous motion parameters in
PyTorch. Both preprocessing and tensor operations run on CPU and CUDA;
SimpleITK image preprocessing only requires the `sitk` extra. Install with
`python -m pip install ".[sitk]"` from the checkout.

```python
import torch
import SimpleITK as sitk
from momo.differentiable import (
    DifferentiablePelvisMotion, PelvisMotionInitialValues,
    preprocess_pelvis_geometry,
)

# SimpleITK CT and a nonempty bowel surrogate on exactly the same lattice.
device = "cuda" if torch.cuda.is_available() else "cpu"
ct = sitk.ReadImage("ct.mha", sitk.sitkFloat32)
bowel_mask = sitk.ReadImage("bowel_mask.mha")
reference = torch.from_numpy(sitk.GetArrayFromImage(ct))[None, None].to(device)
phases = torch.tensor([0.0, 0.25, 0.5, 0.75], device=device)
geometry = preprocess_pelvis_geometry(ct, bowel_mask, device=device)
model = DifferentiablePelvisMotion(
    geometry, reference_phase=0.5,
    initial=PelvisMotionInitialValues(ap_amplitude_mm=3),
).to(device)

forward_fields = model(phases)          # (P,D,H,W,3), world/LPS mm
moving_volumes = model.warp(reference, phases)  # (P,C,D,H,W)
```

The fields map reference coordinates to phase coordinates. `warp` inverts them
before pull sampling, retaining gradients to both motion parameters and voxel
values. The reference phase has exactly zero displacement. For attenuation
volumes, use `padding_mode="zeros"` to represent air outside the grid.

Learnable parameters are LR/AP/SI amplitude scales, a global phase offset,
inhale/exhale exponents, surrogate support extent/blend width, and the
no-deformation blend width. Fixed anatomy has zero displacement; a cubic
smoothstep joins the fixed region to mobile tissue. Anatomical inputs are
detached once and stored as model buffers.

This is a differentiable reformulation of the heuristic pelvis motion model.
Propagated direction components from `momo.heuristics.pelvis_anatomy` are
rotated from image axes to world/LPS without a voxel spacing multiplier. The
model amplitudes are in physical mm, and the heuristic model's hard,
amplitude-dependent support becomes a separate smooth learnable support. Image
grids and field conventions must not be mixed.

The preprocessing function defaults to CPU. Pass `parameters=momo.heuristics.PelvisParameters(...)` to customize the anatomy settings. This replaces the former `legacy_parameters` keyword. The CuPy implementation and the `legacy` extra have been removed.

## Fit motion

For projection fitting, pass `model.warp` output through an external
differentiable projector and backpropagate the projection loss.

For fitting supplied displacement fields, the shared `fit_patient_motion`,
`motion_loss`, `anatomical_region_masks`, and checkpoint APIs accept this model.
Pelvis regions are `whole_surrogate`, `shell`, `core`, and `fixed`.
Checkpoints reject incompatible reference phases or model types.

## Historical validation with the original CUDA preprocessing

On the downloaded COBRA2026 Elekta A002 registered CT resampled to 6 mm, the
existing automatic bowel surrogate and legacy pelvis preprocessing were used
to generate controlled projections at four phases and two cameras per phase.
With only AP amplitude trainable, 120 Adam steps recovered **3.003655 mm** from
a 1 mm initialization toward the known 3 mm target. Projection MSE decreased
from approximately 1.04e-4 to below 1e-9. The minimum sampled fitted Jacobian
was 0.7447; maximum inverse-composition RMS was below 2e-7 mm.

The run used the RTX 5080 and the original native nearest CUDA projector.
The original run outputs are external to this package. This test uses
simulated projections from real pelvic anatomy, not the case's measured
projections. The full motion/projector regression selection passed 52 tests.

## Limits

This remains the existing model's periodic, surrogate-driven pelvic deformation.
It does not model arbitrary bowel peristalsis, gas changes, or bladder filling.
Fixed direction preprocessing and segmentation are not differentiated. Fitting
support, amplitudes, phase, and voxel values together is potentially ambiguous;
start with constrained parameter subsets. Check deformation Jacobians and
inverse-composition residuals: this parameterization does not prevent folding,
and a small inverse residual alone is insufficient.
