"""Tests for the heuristic motion models and their equivalence to the CuPy originals.

The equivalence tests need CuPy, CUDA and the simcbctgenerator test patients
(``MOMO_SIMCBCT_DATA``, default: the sibling simcbctgenerator checkout).
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from momo import Periodic, heuristics
from momo.motion import DirectionalMotion
from momo.anatomy import signed_distance

DATA = Path(os.environ.get(
    "MOMO_SIMCBCT_DATA", Path(__file__).parents[2] / "simcbctgenerator/test/test_data"
))


def _ball(shape, center, radius) -> torch.Tensor:
    grid = torch.stack(torch.meshgrid(*(torch.arange(n) for n in shape), indexing="ij"), -1)
    return (grid - torch.tensor(center)).square().sum(-1) < radius**2


def _thorax(shape=(24, 28, 32)):
    lung = _ball(shape, (12, 14, 9), 6) | _ball(shape, (12, 14, 23), 6)
    heart = _ball(shape, (12, 18, 16), 4)
    spine = _ball(shape, (12, 24, 16), 2)
    return lung, heart, spine


def test_thorax_terms_are_separate_and_spine_is_fixed() -> None:
    lung, heart, spine = _thorax()
    breathing, heartbeat = Periodic(4.0), Periodic(0.8)
    model = heuristics.thorax_motion(
        lung, heart, spine, (2.0, 2.0, 2.0), breathing=breathing, heartbeat=heartbeat,
        lung_support=3.0, heart_support=2.0,
        parameters=heuristics.ThoraxParameters(closing_radius=4.0),
    )
    t = torch.tensor([0.3, 1.1])
    field = model(t)
    assert field.shape == (2, *lung.shape, 3)
    assert torch.allclose(model(0.0), torch.zeros_like(field[0]), atol=1e-6)
    assert (field[:, spine] == 0).all()
    lung_term, heart_term = model.model.models
    assert lung_term.signal is breathing and heart_term.signal is heartbeat
    field.square().sum().backward()
    for parameter in (breathing.period_s, heartbeat.period_s, lung_term.amplitude_mm, heart_term.amplitude_mm):
        assert parameter.grad is not None and parameter.grad.abs() > 0


def test_lung_scale_scales_only_the_breathing_term() -> None:
    lung, heart, spine = _thorax()
    kw = dict(breathing=Periodic(4.0), heartbeat=Periodic(0.8), lung_support=3.0, heart_support=2.0,
              parameters=heuristics.ThoraxParameters(closing_radius=4.0))
    base = heuristics.thorax_motion(lung, heart, spine, (2.0, 2.0, 2.0), **kw)
    scaled = heuristics.thorax_motion(lung, heart, spine, (2.0, 2.0, 2.0), lung_scale=0.25, **kw)
    (lung_b, heart_b), (lung_s, heart_s) = base.model.models, scaled.model.models
    assert torch.allclose(lung_s(0.7), 0.25 * lung_b(0.7))
    assert torch.allclose(heart_s(0.3), heart_b(0.3))


def test_abdomen_passes_lung_options_to_the_thorax_part(monkeypatch) -> None:
    lung, heart, spine = _thorax()
    bowel = torch.zeros_like(lung)
    bowel[1:3, 10:16, 12:20] = True
    zero = torch.zeros(*lung.shape, 3)
    monkeypatch.setattr(heuristics, "pelvis_motion", lambda *a, breathing, **k: DirectionalMotion(zero, 1.0, breathing))
    kw = dict(breathing=Periodic(4.0), heartbeat=Periodic(0.8), heart_support=2.0)
    parameters = heuristics.ThoraxParameters(closing_radius=4.0)
    model = heuristics.abdomen_motion(torch.zeros(lung.shape), lung, heart, spine, bowel, (2.0, 2.0, 2.0),
                                      amplitude=1.0, lung_support=5.0, lung_scale=0.5,
                                      thorax_parameters=parameters, **kw)
    thorax = heuristics.thorax_motion(lung, heart, spine, (2.0, 2.0, 2.0), lung_support=5.0, lung_scale=0.5,
                                      parameters=parameters, **kw)
    weight = heuristics.abdomen_weight(lung, bowel).expand(lung.shape)
    assert torch.allclose(model(0.9), thorax(0.9) * weight[..., None], atol=1e-6)


def test_organ_outside_the_field_of_view_does_not_move() -> None:
    lung, _, spine = _thorax()
    f = heuristics.thorax_fields(lung, torch.zeros_like(lung), spine, (2.0, 2.0, 2.0), lung_support=3.0,
                                 heart_support=2.0, parameters=heuristics.ThoraxParameters(closing_radius=4.0))
    assert (f["heart"] == 0).all() and f["lung"].abs().sum() > 0


def test_abdomen_weight_ramps_between_lung_and_bowel() -> None:
    lung = torch.zeros(10, 2, 2, dtype=torch.bool)
    bowel = torch.zeros_like(lung)
    lung[6:9], bowel[1:3] = True, True
    # As in the legacy model, the ramp starts at the last bowel (or lung) slice.
    expected = torch.tensor([0, 0, 0, 1 / 3, 2 / 3, 1, 1, 1, 1, 1])
    assert torch.allclose(heuristics.abdomen_weight(lung, bowel).flatten(), expected)
    expected = torch.tensor([1, 1, 1, 1, 2 / 3, 1 / 3, 0, 0, 0, 0])
    assert torch.allclose(heuristics.abdomen_weight(lung.flip(0), bowel.flip(0)).flatten(), expected)


def test_lung_moves_everywhere_inside_and_ribs_get_no_si_trend() -> None:
    # The lung fills the left half of the volume, so outside it the surface
    # normal is along x and the SI trend is purely tangential there.
    shape = (12, 12, 32)
    lung = torch.zeros(shape, dtype=torch.bool)
    lung[:, :, :16] = True
    heart = torch.zeros_like(lung)
    heart[4:8, 4:8, 4:8] = True  # inside the lung, out of the way
    spine = torch.zeros_like(lung)
    spine[0, 0, -1] = True
    parameters = heuristics.ThoraxParameters(closing_radius=4.0, lung_trend=(0.0, 0.0, 1.0), lung_apex_weight=1.0,
                                             sliding=True)
    fields = heuristics.thorax_fields(lung, heart, spine, (2.0, 2.0, 2.0), lung_support=3.0,
                                      heart_support=2.0, parameters=parameters)
    si = fields["lung"][..., 2]
    assert torch.allclose(si[:, :, :10], torch.ones(()))  # deep inside: full trend, no fade
    outside = signed_distance(lung, (2.0, 2.0, 2.0)) < -parameters.lung_trend_blend
    assert si[outside].abs().max() < 1e-3


def test_lung_height_weight_falls_from_base_to_apex() -> None:
    lung = torch.zeros(10, 2, 2, dtype=torch.bool)
    lung[2:7] = True
    expected = torch.tensor([1, 1, 1, 0.875, 0.75, 0.625, 0.5, 0.5, 0.5, 0.5])
    assert torch.allclose(heuristics.lung_height_weight(lung, 0.5).flatten(), expected)
    assert torch.allclose(heuristics.lung_height_weight(lung.flip(0), 0.5, superior_is_last=False).flatten(), expected.flip(0))


def test_voxel_to_world_scales_and_rotates() -> None:
    field = torch.tensor([[[[1.0, 2.0, 3.0]]]])
    flip_x = torch.diag(torch.tensor([-1.0, 1.0, 1.0]))
    world = heuristics.voxel_to_world(field, (0.5, 1.0, 2.0), flip_x)
    assert torch.allclose(world.flatten(), torch.tensor([-0.5, 2.0, 6.0]))


# --- equivalence with momo.legacy (CuPy) on the simcbctgenerator test patients ---

try:
    import cupy as cp
    import SimpleITK as sitk
except ImportError:
    cp = sitk = None
legacy_required = pytest.mark.skipif(
    cp is None or not torch.cuda.is_available() or not (DATA / "thorax/ct.mha").exists(),
    reason="needs CuPy, CUDA and the simcbctgenerator test data",
)
# Propagated directions differ only by CuPy's float32 summed-area-table rounding.
DIRECTION_ATOL = 5e-3


def _cuda(image) -> torch.Tensor:
    return torch.from_numpy(sitk.GetArrayFromImage(image)).cuda()


def _assert_equal(legacy, ours: torch.Tensor) -> None:
    legacy = cp.asnumpy(legacy) if isinstance(legacy, cp.ndarray) else np.asarray(legacy)
    assert np.array_equal(legacy, ours.cpu().numpy())


def _assert_close(legacy, ours: torch.Tensor, atol: float) -> None:
    legacy = cp.asnumpy(legacy) if isinstance(legacy, cp.ndarray) else np.asarray(legacy)
    assert np.abs(legacy - ours.cpu().numpy()).max() <= atol


@pytest.fixture(scope="module")
def thorax_patient():
    ct = sitk.ReadImage(str(DATA / "thorax/ct.mha"))
    labels = sitk.ReadImage(str(DATA / "thorax/mask.mha"))
    masks = {name: labels == i for i, name in enumerate(("heart", "aorta", "lung", "spine"), start=1)}
    return ct, masks


@legacy_required
def test_thorax_matches_legacy(thorax_patient) -> None:
    from momo.legacy.motion_deformation_model_thorax import MotionDeformationModelThorax
    from momo.legacy.timing import MotionTiming

    ct, masks = thorax_patient
    legacy = MotionDeformationModelThorax(MotionDeformationModelThorax.ParamsMotionDeformation(), MotionTiming(20, 80))
    legacy.computeMotionDeformation(ct, masks, 10.0, 3.0)
    lung, heart, spine = (_cuda(masks[name]) > 0 for name in ("lung", "heart", "spine"))
    legacy_parameters = heuristics.ThoraxParameters()
    fields = heuristics.thorax_fields(lung, heart, spine, ct.GetSpacing(), lung_support=10.0, heart_support=3.0,
                                      parameters=legacy_parameters)
    _assert_equal(1 - legacy.no_deformation_cp, fields["mobility"])
    _assert_close(legacy.displacement_field_lung, fields["lung"], DIRECTION_ATOL)
    _assert_close(legacy.displacement_field_heart, fields["heart"], DIRECTION_ATOL)

    model = heuristics.thorax_motion(
        lung, heart, spine, ct.GetSpacing(), breathing=Periodic(3.0), heartbeat=Periodic(0.75),
        lung_support=10.0, heart_support=3.0, parameters=legacy_parameters,
    )
    for t in (0.4, 1.3):
        expected = torch.as_tensor(legacy.getMotionField_cp(np.array([t])), device="cuda").float()
        expected = heuristics.voxel_to_world(expected, ct.GetSpacing())
        _assert_close(expected.cpu().numpy(), model(t).detach(), 3 * DIRECTION_ATOL)


@legacy_required
def test_pelvis_matches_legacy() -> None:
    from momo.legacy.motion_deformation_model_pelvis import MotionDeformationModelPelvis
    from momo.legacy.timing import MotionTiming

    ct = sitk.ReadImage(str(DATA / "ct_dummy.nii.gz"))
    surrogate = sitk.Cast(sitk.ReadImage(str(DATA / "mask_dummy.nii.gz")) != 0, sitk.sitkUInt8)
    parameters = MotionDeformationModelPelvis.ParamsMotionDeformation()
    parameters.createDebugOutput = True
    legacy = MotionDeformationModelPelvis(parameters, MotionTiming(20))
    legacy.computeMotionDeformation(ct, surrogate, 5.0)
    fields = heuristics.pelvis_fields(_cuda(ct), _cuda(surrogate) > 0, ct.GetSpacing(), amplitude=5.0)
    _assert_equal(legacy.debugOutput.weights, fields["weight"])
    _assert_equal(1 - legacy.debugOutput.no_deformation, fields["mobility"])
    _assert_close(legacy.debugOutput.propagated_gradient, fields["direction"], DIRECTION_ATOL)
    amount = 5.0 * fields["weight"] * fields["mobility"]
    _assert_close(legacy.displacement_field, fields["direction"] * amount[..., None], 5.0 * DIRECTION_ATOL)


@legacy_required
def test_abdomen_weight_matches_legacy(thorax_patient) -> None:
    from momo.legacy.motion_deformation_model_abdomen import (
        MotionDeformationModelAbdomen,
    )
    from momo.legacy.timing import MotionTiming

    ct, masks = thorax_patient
    bowel = np.zeros(sitk.GetArrayViewFromImage(ct).shape, dtype=np.uint8)
    bowel[:12, 150:250, 150:300] = 1
    legacy = MotionDeformationModelAbdomen(MotionDeformationModelAbdomen.ParamsMotionDeformation(), MotionTiming(20, 80))
    legacy.computeMotionDeformation(ct, {**masks, "bowel": sitk.GetImageFromArray(bowel)}, 10.0, 3.0)
    weight = heuristics.abdomen_weight(_cuda(masks["lung"]) > 0, torch.from_numpy(bowel).cuda() > 0)
    _assert_equal(legacy._w_thorax_cp[..., 0], weight)


def test_by_default_the_chest_wall_moves_with_the_lung_and_sliding_is_opt_in() -> None:
    shape = (12, 12, 32)
    lung = torch.zeros(shape, dtype=torch.bool)
    lung[:, :, :16] = True
    heart, spine = torch.zeros_like(lung), torch.zeros_like(lung)
    spine[0, 0, -1] = True
    kw = dict(lung_support=3.0, heart_support=2.0)
    p = dict(closing_radius=4.0, lung_trend=(0.0, 0.0, 1.0), lung_apex_weight=1.0)
    wall = (~lung) & (signed_distance(lung, (2.0, 2.0, 2.0)) > -6.0)  # chest wall next to the lung
    default = heuristics.thorax_fields(lung, heart, spine, (2.0, 2.0, 2.0), parameters=heuristics.ThoraxParameters(**p), **kw)
    sliding = heuristics.thorax_fields(lung, heart, spine, (2.0, 2.0, 2.0),
                                       parameters=heuristics.ThoraxParameters(**p, sliding=True), **kw)
    assert (default["lung"][wall][:, 2] > 0.5).all()
    assert sliding["lung"][wall][:, 2].abs().mean() < default["lung"][wall][:, 2].abs().mean()
