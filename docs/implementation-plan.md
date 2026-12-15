# MoMo implementation plan

Keep 0.1.0 as the reproducible, low-cost respiratory baseline for CBCT artifact simulation. New motion components are opt-in. The sequence below is proposed. Steps 2 onward begin after publication.

## 1. Release the existing model

1. Review the release diff, including the installation guide, optional tests and third-party notices. Keep the local review, untracked integration experiments, patient data and generated outputs outside release archives. Confirm the repository owner and rights to distribute the source.
2. Once a remote is available, check its history before choosing the release branch. Add project URLs to package metadata and link the guides to the release tag. Keep the distribution name `momo-torch`, import name `momo` and version 0.1.0. Verify PyPI name availability and publishing access.
3. Build from the reviewed commit with `uv build` in a clean checkout. Confirm the source archive and wheel include the license and exclude the retired CuPy implementation and CUDA kernels. Install the wheel and source distribution in separate fresh environments. Run the README outside the checkout, core tests without extras, SimpleITK tests, and all GPU parity tests. Record versions and skips.
4. Tag the tested commit `v0.1.0`, push it to the agreed remote and publish the verified pair to PyPI after authorization. Reinstall from the index in a fresh environment and repeat the CPU example. Archive hashes and test results. Describe the rank-one pelvic field, shared thoracic respiratory timing, and checkpoint geometry restriction in release notes. Do not promise workshop presets until recovered.

## 2. Establish two baselines before adding parameters

- Freeze tiny synthetic cases for thorax, abdomen and pelvis. Save expected fields at reference, extrema and intermediate phases, plus warped CTs. In the simulator, freeze acquisition times, angles, geometry, phantom and reconstruction settings.
- Compare static, 0.1.0 and each candidate under the same acquisition. Record preprocessing time separately from per-view evaluation, inversion, projection, total scan time and peak memory. Measure warm runs on named hardware with synchronization. Include one full-resolution scan and a short CI case.
- Preserve the original defaults and checkpoint fixtures. Resolve stale derived lung geometry on load and boundary-only masks in separate tested fixes. A disabled component must reproduce the baseline within measured numerical tolerance and avoid extra dense fields.

## 3. Define evidence for realism

Before fitting, choose a target acquisition duration and organ for each experiment. Obtain authorized time-resolved scans or independently annotated landmarks and contours. Split by patient before selecting parameters. Record voxel spacing, temporal resolution, annotation disagreement and registration uncertainty. Use independent annotations to check registration-derived targets.

Predefine acceptable error per organ from measurement uncertainty and the intended CBCT experiment. Compare held-out landmark error, centroid excursion along each axis, phase lag, trajectory shape, contour distances and organ volume change. Report distributions and worst cases by patient. Check fixed anatomy, interface gaps, inverse residuals and nonpositive Jacobians. Investigate every fold in a region intended to deform smoothly. Allow lung volume change and test other tissue constraints separately.

Compare simulated projections and reconstructed artifacts with matched observations when available. Quantify edge spread, double contours and streaks in predefined regions against a static control. Match geometry, reconstruction and noise. A successful synthetic recovery test establishes implementation correctness. Label a model experimental until it meets predeclared anatomical and imaging criteria on held-out data.

## 4. Separate signals from anatomy

Extend `signals.py` with independent inspiration, expiration and hold durations, sampled traces, amplitude variability and baseline drift. Use acquisition seconds at the simulator boundary, explicit cycles for fitting and a documented reference state. Test units, interpolation, repeated cycles, irregular sampling, seeds, derivatives and exact reference subtraction.

Recover the RIME source and confirm redistribution rights. Version the original names, units and conventions. Separate temporal waveforms from anatomical weights. Test against workshop traces and fields, including extrema and timing. Keep patient geometry out of presets.

## 5. Build the first organ model end to end

Start with diaphragm-driven liver motion to test a shared respiratory driver across the thorax and abdomen. Cache raw anatomical directions and supports once. Keep support, trend, sliding and apex attenuation in one layer each. Reuse `MotionModel` and `DirectionalMotion` for reference-space components. Define explicit transforms for local rotations about organ centroids. Sum additive displacements in a common reference frame and compose sequential transforms in a tested order.

1. Fit independent left and right diaphragm excursions plus chest-wall expansion. Evaluate each against held-out landmarks.
2. Transport the liver with the right diaphragm. Add residual translation, rotation or delay one at a time. Avoid applying the respiratory displacement twice. Measure liver-dome agreement and internal landmark motion.
3. Add a flow-dependent spatial component only if it improves inhale/exhale trajectories at matched respiratory volume. Check parameter recovery under projection noise.
4. Evaluate projections in small time batches, warp once per view and reuse cached bases. Compare runtime and realism with step 2. Keep the simplest variant meeting step 3.

## 6. Extend one anatomical region at a time

| Order | Implementation | Evidence required before promotion |
| --- | --- | --- |
| Pelvis | Separate abdominal wall, SI transmission and pelvic floor fields. Allow independent lag. Add organ-specific residuals only where observed. | Compare against 0.1.0 on trajectories, relative organ motion and fixed bone drift. |
| Kidneys and spleen | Share diaphragm transport with organ-specific gains and delays. | Measure left/right excursion and phase differences on independent cases. |
| Heart | Combine respiratory transport with a separate cardiac clock and local deformation. | Evaluate respiratory displacement and cardiac contraction separately using suitable gated data. |
| Bowel, bladder and rectum | Introduce localized waves or slow changes only for acquisition windows that support them. Model changing gas or contents separately from tissue warping. | Validate temporal scale, localized displacement and volume or intensity changes with time-resolved data. |

For each addition, ship an optional component, a synthetic example, missing-mask behavior, gradient and geometry tests, a runtime comparison and a short validation report. If the evidence is insufficient, expose it as an experimental artifact generator and document the limitation.
