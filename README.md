# MoMo

MoMo generates motion fields in PyTorch for simulating motion artifacts in cone-beam CT (CBCT). Compute anatomical directions once, evaluate displacement at each projection time, then warp the reference volume before projection. Bring your own CBCT projector.

Version 0.1.0 is a lightweight research baseline for controlled respiratory motion. It supports thorax, abdomen and pelvis simulations, differentiable warping and displacement-field fitting. The pelvic model uses a single periodic deformation driven by a surrogate mask. The models do not establish patient-specific physiological accuracy.

## Install

Use Python 3.13 or newer with a compatible PyTorch build. From the repository root, run `python -m pip install .`. For an indexed release, use `python -m pip install momo-torch`. Import it as `momo`.

| Workflow | Local install | Requirements |
| --- | --- | --- |
| Tensor models, heuristics, warping and fitting | `python -m pip install .` | CPU or CUDA |
| SimpleITK thorax preprocessing with supplied bases | `python -m pip install ".[sitk]"` | CT and masks |
| Legacy pelvis preprocessing | `python -m pip install ".[sitk,legacy]"` | SimpleITK, CuPy and compatible CUDA 12.x environment |

## Simulate a moving object on CPU

This toy example shifts a cube 2 mm in the positive world z direction after one second. Each output volume can be projected at its acquisition angle.

```python
import torch
import momo

ct = torch.zeros(1, 1, 16, 16, 16)
ct[:, :, 5:9, 5:9, 5:9] = 1
direction = torch.zeros(16, 16, 16, 3)
direction[..., 2] = 1
motion = momo.DirectionalMotion(direction, 2.0, momo.Periodic(period_s=4.0))
times = torch.tensor([0.0, 1.0])
spacing = (1.0, 1.0, 1.0)
orientation = torch.eye(3)

with torch.no_grad():
    forward = motion(times)
    pull = momo.invert_displacement(forward, spacing, orientation)
    moving = momo.warp_volume(ct.expand(2, -1, -1, -1, -1), pull, spacing, orientation)

assert moving.shape == (2, 1, 16, 16, 16)
assert moving[1, 0, 10, 6, 6] > 0.99
```

## Choose a model

- Use `momo.heuristics.thorax_motion`, `abdomen_motion` or `pelvis_motion` with tensor masks and signals in **seconds**. The thorax accepts independent breathing and heartbeat signals.
- Use `momo.DifferentiableThoraxAbdomenMotion` or `momo.DifferentiablePelvisMotion` to fit fields at respiratory phases in **cycles**. With a constant period and zero phase offset, use `phases = (times / period_s) % 1`. Match the reference phase to your CT. The default is 0.5. The differentiable thorax heart term shares the breathing signal.

Forward fields have shape `(T,D,H,W,3)` for a vector of times or phases, with components in world/LPS (x, y, z) millimetres. The fitting models' `warp` method handles inversion. For large scans, evaluate small groups of views to limit memory use.

See `docs/differentiable-motion.md` and `docs/differentiable-pelvis.md` in the source distribution. The real-data examples require external inputs. MoMo was extracted from [simcbctgenerator](https://github.com/openvoxelmed/simcbctgenerator).

## Tests

From a checkout, run `uv run pytest -q -rs` for the core suite. The project uv configuration selects the CUDA 12.8 torch index. For GPU comparisons, set `MOMO_SIMCBCT_DATA` to the simulator's `test/test_data` directory and run `uv run --all-extras pytest -q -rs` on a compatible GPU. Check the skip summary for missing integrations.

## License

MoMo is licensed under Apache 2.0. Bundled third-party code retains its own notices under `momo/legacy/cucim_operation`.
