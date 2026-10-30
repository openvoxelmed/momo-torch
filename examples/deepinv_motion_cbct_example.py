"""Motion-compensated CBCT reconstruction with deepinv and a momo motion model.

Simulates a thorax CBCT with breathing and heart motion (Elekta geometry, no
scatter, no noise, monochromatic), then reconstructs it three ways:

1. FDK (RTK), which ignores the motion,
2. least squares (CG) with the static CBCT operator,
3. least squares (CG) with ``MotionCBCT``, which warps the reference volume by
   the known motion model before projecting.

Both CG reconstructions start from the FDK image and run coarse to fine: first
on a 2x coarser volume and 2x2-binned detector, where the motion operator groups
the projections into breathing-phase bins (one warp per bin), then at full
resolution, where every projection is warped to its own time.

Runs in the simcbctgenerator environment, which has momo-torch installed:
    cd ../simcbctgenerator
    uv run --extra deepinv python ../momo-torch/examples/deepinv_motion_cbct_example.py

Uses simcbctgenerator's test/test_data/thorax/ct.mha and mask.mha (labels
1=heart, 2=aorta, 3=lung, 4=spine). CUDA is required.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from simcbctgenerator import MotionConfig, ProjectionPipeline
from simcbctgenerator.cbct_reconstruction import SyntheticCBCTReconstruction
from simcbctgenerator.generate_4d_ct import FourDCTGenerator
from simcbctgenerator.generate_projections import DRRGenerator
import torch.nn.functional as F
from simcbctgenerator.projector.deepinv_physics import (
    MotionCBCT,
    bin_projections,
    line_integrals_from_frames,
    upsample,
)


def phase_binned_times(times: np.ndarray, period_s: float, bins: int) -> np.ndarray:
    """Replace each time by the centre of its breathing-phase bin (within the first cycle)."""
    phase_bin = np.floor((times / period_s) % 1.0 * bins)
    return (phase_bin + 0.5) / bins * period_s


def coarse_to_fine(fine, coarse, y, x0, coarse_iterations, fine_iterations):
    """CG on the coarse operator from ``x0``, then CG on the fine one from the upsampled result."""
    with torch.no_grad():
        x = coarse.A_dagger(bin_projections(y, 2), solver="CG", max_iter=coarse_iterations,
                            tol=1e-6, init=F.avg_pool3d(x0, 2))
        x = upsample(x, fine.volume_shape)
        return fine.A_dagger(y, solver="CG", max_iter=fine_iterations, tol=1e-6, init=x)


def save_volume(array: torch.Tensor, reference: sitk.Image, path: Path) -> None:
    image = sitk.GetImageFromArray(array.squeeze().cpu().numpy())
    image.CopyInformation(reference)
    sitk.WriteImage(image, str(path))


def main() -> None:
    data = Path(__file__).resolve().parents[2] / "simcbctgenerator/test/test_data"
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--output-dir", type=Path, default=Path("examples/output/deepinv_motion_cbct"))
    parser.add_argument("--bins", type=int, default=10, help="breathing-phase bins on the coarse level")
    parser.add_argument("--coarse-iterations", type=int, default=20)
    parser.add_argument("--fine-iterations", type=int, default=10)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ct = sitk.ReadImage(str(args.data / "thorax/ct.mha"))
    labels = sitk.ReadImage(str(args.data / "thorax/mask.mha"))
    names = ("heart", "aorta", "lung", "spine")

    # Simulator pieces, as ProjectionPipeline uses them, with only motion switched on.
    pipeline = ProjectionPipeline(vendor="elekta", gpu=True, no_scatter=True, no_noise=True)
    config = pipeline._create_simulator().build_system_config(
        args.data / "geometry_elekta.xml", args.data / "metadata_elekta.yaml"
    )
    # The open beam reads exactly the uint16 ceiling, so no detector pixel saturates.
    config.physics.saturation_factor = 1.0
    patient = pipeline._patient_from_image(ct)
    patient.motion_surrogate = {name: sitk.Cast(labels == i, sitk.sitkUInt8) for i, name in enumerate(names, 1)}
    motion_config = MotionConfig(
        motion_type="THORAX", amplitude_breathing=10.0, amplitude_heart=3.0, frequency_breathing=15,
        frequency_heartbeat=70, time_per_projection=0.18, uncertainty=0.0,
    )
    motion = FourDCTGenerator(motion_config)
    motion.initialize(patient)

    print("[1/4] Simulating the motion-corrupted projections ...")
    projection_dir = args.output_dir / "projections"
    drr = DRRGenerator(projection_dir, config)
    frames = drr.generate_all_projections(patient, ct_generator=motion, return_projections=True)
    open_beam = drr.acquisition.open_beam_value(config.physics.saturation_factor)
    y = line_integrals_from_frames(sitk.GetArrayFromImage(frames), open_beam).cuda()[None, None]

    print("[2/4] FDK ...")
    fdk = SyntheticCBCTReconstruction(config, gpu=True).reconstruct(projection_dir)
    sitk.WriteImage(fdk, str(args.output_dir / "fdk.mha"))

    # The reference state is the CT itself; the operators reconstruct its attenuation (mm^-1).
    truth = drr.density[None, None]
    body = truth > 30 / 53220  # everything above air (-970 HU), lungs included
    fdk_on_grid = sitk.Resample(fdk, patient.ct_image, sitk.Transform(), sitk.sitkLinear, -1000.0)
    x0 = ((torch.from_numpy(sitk.GetArrayFromImage(fdk_on_grid)).cuda() + 1000) / 53220).clamp_min(0)[None, None]

    static = MotionCBCT.from_drr_generator(drr, implicit_backward_solver=False)
    times = np.arange(len(static.cameras)) * motion_config.time_per_projection
    compensated = MotionCBCT.from_drr_generator(
        drr, motion=lambda t: motion.model(t).detach(), times=times, implicit_backward_solver=False
    )
    binned = phase_binned_times(times, motion_config.time_per_breathing_cycle, args.bins)
    operators = {
        "cg_static": (static, static.coarsen()),
        "cg_motion": (compensated, compensated.coarsen(times=binned)),
    }

    results = {"fdk": (x0 - truth)[body].square().mean().sqrt().item()}
    for step, (name, (fine, coarse)) in enumerate(operators.items(), start=3):
        print(f"[{step}/4] CG with the {name.removeprefix('cg_')} operator, coarse to fine ...")
        start = time.time()
        x = coarse_to_fine(fine, coarse, y, x0, args.coarse_iterations, args.fine_iterations)
        results[name] = (x - truth)[body].square().mean().sqrt().item()
        print(f"  {time.time() - start:.0f} s, RMSE in body {results[name] * 53220:.0f} HU")
        save_volume(x, ct, args.output_dir / f"{name}.mha")
    save_volume(truth, ct, args.output_dir / "truth.mha")
    save_volume(x0, ct, args.output_dir / "fdk_on_grid.mha")

    print("\nRMSE against the reference-state attenuation:")
    for name, rmse in results.items():
        print(f"  {name:10s} {rmse * 53220:6.0f} HU")
    print(f"Volumes written to {args.output_dir}")


if __name__ == "__main__":
    main()
