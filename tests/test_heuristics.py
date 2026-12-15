"""Deterministic CPU regression tests and optional GPU parity for heuristic motion models."""

import math

import pytest
import torch

from momo import Periodic, heuristics
from momo.anatomy import signed_distance
from momo.motion import DirectionalMotion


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


def _pelvis(shape: tuple[int, int, int] = (18, 34, 22)):
    ct = torch.full(shape, -1000.0, dtype=torch.float32)
    ct[2:16, 2:32, 2:20] = 50.0
    ct[6:12, 14:17, 8:14] = 600.0  # deep posterior bone
    ct[9, 31, 11] = 600.0  # superficial high-HU voxel excluded by min_bone_depth
    surrogate = torch.zeros(shape, dtype=torch.bool)
    surrogate[6:12, 5:8, 8:14] = True
    return ct, surrogate


def test_pelvis_anatomy_preserves_masks_full_distances_and_directions() -> None:
    ct, surrogate = _pelvis()
    spacing = (2.0, 2.0, 2.0)
    anatomy = heuristics.pelvis_anatomy(ct, surrogate, spacing)

    assert anatomy["body"][9, 10, 11] and not anatomy["body"][0, 0, 0]
    assert anatomy["bone"][6:12, 14:17, 8:14].all()
    assert not anatomy["bone"][9, 31, 11]
    assert anatomy["bone"].sum() == 6 * 3 * 6

    expected_surrogate_sd = signed_distance(surrogate, spacing)
    expected_no_def_sd = signed_distance(anatomy["no_deformation"], spacing)
    assert torch.equal(anatomy["surrogate_signed_distance"], expected_surrogate_sd)
    assert torch.equal(anatomy["no_deformation_signed_distance"], expected_no_def_sd)
    # Verify full signed distances extend beyond default distant_threshold (40 mm) and fixed_blend (30 mm).
    assert anatomy["surrogate_signed_distance"][0, 33, 21] == pytest.approx(
        -2.0 * math.sqrt(6**2 + 26**2 + 8**2), abs=1e-4
    )
    assert anatomy["surrogate_signed_distance"].min() < -40.0
    assert anatomy["no_deformation_signed_distance"].min() < -30.0

    assert torch.equal(
        anatomy["distant"],
        anatomy["body"] & (anatomy["surrogate_signed_distance"] < -40.0),
    )
    assert anatomy["distant"].any()
    assert anatomy["no_deformation"][6:12, 11:20, 8:14].all()
    assert not anatomy["no_deformation"][surrogate].any()
    assert not anatomy["no_deformation"][9, 26, 11]

    # Anterior body face normal aligns with main_direction=(0, 1, 0); posterior face is attenuated to zero.
    assert torch.allclose(
        anatomy["direction"][9, 5, 11], torch.tensor([0.0, 1.0, 0.0]), atol=1e-4
    )
    assert anatomy["direction"][9, 30, 11].abs().max() < 1e-4

    # Distant tissue also contributes to no_deformation when thick enough to survive distant_margin.
    distant_params = heuristics.PelvisParameters(distant_threshold=26.0, distant_margin=4.0)
    anatomy_distant = heuristics.pelvis_anatomy(ct, surrogate, spacing, parameters=distant_params)
    assert anatomy_distant["no_deformation"][9, 26, 11]


def test_pelvis_fields_and_motion_are_consistent_and_fixed_on_bone() -> None:
    ct, surrogate = _pelvis()
    spacing = (2.0, 2.0, 2.0)
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    anatomy = heuristics.pelvis_anatomy(ct, surrogate, spacing)
    fields = heuristics.pelvis_fields(ct, surrogate, spacing, amplitude=3.0)

    assert torch.equal(fields["direction"], anatomy["direction"])
    assert (fields["weight"][surrogate] == 1.0).all()
    assert (fields["mobility"][anatomy["no_deformation"]] == 0.0).all()
    assert fields["mobility"][surrogate].min() > 0.2

    breathing = Periodic(4.0)
    model = heuristics.pelvis_motion(
        ct, surrogate, spacing, breathing=breathing, amplitude=3.0, direction=rotation
    )
    assert torch.allclose(model(0.0), torch.zeros(*ct.shape, 3), atol=1e-6)
    expected = heuristics.voxel_to_world(
        3.0 * fields["direction"] * (fields["weight"] * fields["mobility"])[..., None],
        spacing,
        rotation,
    )
    at_peak = model(1.0)
    assert torch.allclose(at_peak, expected, atol=1e-5)
    assert (at_peak[anatomy["no_deformation"]] == 0.0).all()
    # Away from the peak the derivative with respect to the period is nonzero.
    model(0.5).square().sum().backward()
    assert breathing.period_s.grad is not None and breathing.period_s.grad.abs() > 0
    assert model.model.amplitude_mm.grad is not None and model.model.amplitude_mm.grad.abs() > 0


def test_abdomen_motion_blends_thorax_and_pelvis_on_cpu() -> None:
    shape = (24, 24, 22)
    spacing = (2.0, 2.0, 2.0)
    ct = torch.full(shape, -1000.0, dtype=torch.float32)
    ct[2:22, 2:22, 2:20] = 50.0
    ct[4:20, 16:19, 9:13] = 600.0
    lung = torch.zeros(shape, dtype=torch.bool)
    lung[14:20, 6:14, 5:10] = True
    lung[14:20, 6:14, 12:17] = True
    heart = torch.zeros(shape, dtype=torch.bool)
    heart[15:19, 8:12, 9:13] = True
    spine = torch.zeros(shape, dtype=torch.bool)
    spine[4:20, 16:19, 9:13] = True
    bowel = torch.zeros(shape, dtype=torch.bool)
    bowel[4:8, 5:9, 8:14] = True

    breathing, heartbeat = Periodic(4.0), Periodic(0.8)
    thorax_params = heuristics.ThoraxParameters(closing_radius=4.0)
    abdomen = heuristics.abdomen_motion(
        ct, lung, heart, spine, bowel, spacing,
        breathing=breathing, heartbeat=heartbeat, amplitude=2.0, heart_support=2.0,
        thorax_parameters=thorax_params,
    )
    thorax = heuristics.thorax_motion(
        lung, heart, spine, spacing,
        breathing=breathing, heartbeat=heartbeat, lung_support=2.0, heart_support=2.0,
        parameters=thorax_params,
    )
    pelvis = heuristics.pelvis_motion(ct, bowel, spacing, breathing=breathing, amplitude=2.0)
    weight = heuristics.abdomen_weight(lung, bowel)[..., None]

    t = torch.tensor([0.0, 0.8])
    field = abdomen(t)
    assert field.shape == (2, *shape, 3)
    assert torch.allclose(field[0], torch.zeros(*shape, 3), atol=1e-6)
    assert torch.allclose(field[1], thorax(0.8) * weight + pelvis(0.8) * (1 - weight), atol=1e-5)
    assert (field[1, spine] == 0.0).all()
    assert field[1, lung].abs().max() > 0 and field[1, bowel].abs().max() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_heuristics_gpu_matches_cpu() -> None:
    lung, heart, spine = _thorax()
    for sliding in (False, True):
        params = heuristics.ThoraxParameters(closing_radius=4.0, sliding=sliding)
        cpu = heuristics.thorax_fields(
            lung, heart, spine, (2.0, 2.0, 2.0), lung_support=3.0, heart_support=2.0, parameters=params
        )
        gpu = heuristics.thorax_fields(
            lung.cuda(), heart.cuda(), spine.cuda(), (2.0, 2.0, 2.0),
            lung_support=3.0, heart_support=2.0, parameters=params,
        )
        for key in cpu:
            torch.testing.assert_close(gpu[key].cpu(), cpu[key], atol=1e-5, rtol=1e-5)

    ct, surrogate = _pelvis()
    cpu_anatomy = heuristics.pelvis_anatomy(ct, surrogate, (2.0, 2.0, 2.0))
    gpu_anatomy = heuristics.pelvis_anatomy(ct.cuda(), surrogate.cuda(), (2.0, 2.0, 2.0))
    for key, value in cpu_anatomy.items():
        if value.dtype == torch.bool:
            assert torch.equal(gpu_anatomy[key].cpu(), value)
        else:
            torch.testing.assert_close(gpu_anatomy[key].cpu(), value, atol=1e-5, rtol=1e-5)

    cpu_pelvis = heuristics.pelvis_fields(ct, surrogate, (2.0, 2.0, 2.0), amplitude=3.0)
    gpu_pelvis = heuristics.pelvis_fields(ct.cuda(), surrogate.cuda(), (2.0, 2.0, 2.0), amplitude=3.0)
    for key in cpu_pelvis:
        torch.testing.assert_close(gpu_pelvis[key].cpu(), cpu_pelvis[key], atol=1e-5, rtol=1e-5)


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


def test_cropped_pelvis_without_fixed_tissue_remains_mobile():
    ct, surrogate = _pelvis()
    ct.clamp_max_(50)
    params = heuristics.PelvisParameters(distant_threshold=100)
    fields = heuristics.pelvis_fields(ct, surrogate, (2., 2., 2.), amplitude=8., parameters=params)
    assert (fields["mobility"] == 1).all()
    assert (fields["weight"] == 1).all()
    assert fields["direction"].abs().max() > 0
