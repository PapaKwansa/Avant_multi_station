# P1-A002: local COMSOL-pressure-to-analytical-strain diagnostic

**Status:** planned. No results or runtime are claimed in this note.

**Execution location:** Henry's local Windows computer, existing `vrugt`
environment. Escalation to Palmetto will be considered only after observing local
cost or establishing that the required workload will exceed available resources.

## 1. Scientific question

When the analytical mechanics calculation is driven by spatial pressure changes
exported from COMSOL, how closely does it reproduce COMSOL's shallow vertical
strain at fixed, common physical parameters?

## 2. Why this experiment is next

P1-A001 tested internal consistency of the production mechanics kernel. An
independent numerical comparison now provides a different source of evidence.

A direct comparison of an FV-to-strain run with a coupled COMSOL run would mix
hydraulic solver differences, storage assumptions, pressure mapping, mechanical
response and boundary effects. Supplying COMSOL's own pressure changes to the
analytical calculation removes the difference between the two hydraulic solves
from this first comparison.

Remaining differences can still arise from reconstruction of the exported
pressure field, cuboid averaging and quadrature, the mechanics implementations,
finite COMSOL boundaries, receiver discretization, or conventions. The design
reduces confounding; it does not isolate the kernel perfectly without further
mapping and COMSOL convergence evidence.

This is a prescribed-pressure mechanical comparison. It does not yet answer how
uniaxial storage differs from a fully coupled flow calculation. That question
requires a separate controlled hydraulic/coupling comparison.

## 3. Existing implementation

Use the committed adapter and runner:

- `scripts/validation/compare_axisymmetric_comsol_mechanics.py`
- `src/avant_model/verification/axisymmetric_mechanics.py`
- `configs/verification/axisymmetric_mechanics_001.json`
- `docs/verification/axisymmetric_mechanics_001.md`

Inspected version:
`bed2e2e439e01337cc24c8a933c0ce405c8f7928`.

The runner imports the repository's `src` tree explicitly and checks the
normalized Git blob of the analytical mechanics implementation. The production
blob inspected at this commit matches the configured value:
`72abc30ad6ec9af972090592b04e2ab6373e132e`.

Use a new output directory. The runner deliberately refuses to overwrite one.

## 4. Physical controls

Use the existing COMSOL case parameters. Do not substitute P1-A001's illustrative
kernel-test parameters.

| Quantity | Configured value |
| --- | --- |
| Outer loading radius | 5000 m |
| Pressure-free core radius | 0.75 m |
| Loaded horizon elevations | -530 to -525 m |
| Equivalent source center depth | 527.5 m |
| Loaded horizon thickness | 5 m |
| Homogeneous Young's modulus | 8.0e9 Pa |
| Poisson's ratio | 0.25 |
| Pressure-loading Biot coefficient | 0.9 |
| Receiver depth | 30 m |
| Receivers | Eight configured benchmark radial positions |
| Compared strain component | ZZ |
| Default evaluation meridian | 17 degrees |

Source properties come from the configured benchmark setup; the CSV files alone
do not prove these were the properties assigned in the COMSOL model. Check against
the model/export documentation if those assignments are uncertain.

The pressure-free core is a loading mask in this adapter; it does not by itself
introduce a traction-free mechanical borehole cavity.

The COMSOL benchmark is axisymmetric. Shallow ZZ can be evaluated along one
meridian under that symmetry. This is not a validation of arbitrary horizontal
tensor rotation or a heterogeneous rectangular reservoir.

## 5. Required local exports

Under `datasets/comsol/axisymmetric_theis_001/raw/`:

- `pressure_fields/horizon_pressure_field_injection.csv`
- `pressure_fields/horizon_pressure_field_recovery.csv`
- `monitors/pressure_injection.csv`
- `monitors/pressure_recovery.csv`
- `monitors/shallow_strain_injection.csv`
- `monitors/shallow_strain_recovery.csv`

Their presence on Henry's computer must be checked. This note does not claim they
are available in a clean Git checkout.

Keep the raw files unchanged. The adapter records their hashes.

Conventions:

- Field variable `vf_dp` is already pressure change in Pa. Do not subtract a
  hydrostatic baseline from it again.
- Pressure-monitor exports contain absolute pressure in Pa. The adapter uses the
  configured hydrostatic reference for its reconstruction audit.
- Export field coordinates use elevation negative downward; the analytical
  kernel uses depth positive downward.
- Saved field times are explicitly interpreted as hours by the configuration and
  checked against monitor times.
- Raw strain is dimensionless; comparison outputs are in nanostrain.
- Injection and recovery each contain a 19 h state. Retain both with their phase
  labels. They are distinct exports, not interchangeable duplicate rows.

Selected states: injection 0, 1 and 19 h; recovery 19, 19.5, 24, 48 and 96 h.
This is eight phase/time states, yielding 64 ZZ comparisons across eight receivers.

## 6. Numerical procedure and why it is used

1. Read and check field, pressure-monitor and strain-monitor exports.
2. Reconstruct exported r-z pressure samples with piecewise-linear interpolation.
   This is an approximation to the exported pressure field, not COMSOL's original
   finite-element interpolation.
3. Average reconstructed pressures over Cartesian cuboids covering the annular
   loading region.
4. Evaluate each cuboid's unit-pressure analytical strain and superpose the
   pressure-weighted contributions.
5. Compare predicted ZZ with exported COMSOL ZZ at the same selected states and
   receiver positions, with no fitted physical parameter or amplitude.

The radial reference pressure-volume integral uses the axisymmetric volume
factor `2*pi*r`. Cartesian cuboid averaging uses Cartesian volume weights.
Do not apply the radial Jacobian to Cartesian tiles or multiply the already
volume-integrated finite-cuboid kernel by volume a second time.

The initial field near the well and the difference between injection/recovery
19 h fields are known issues documented by the existing workflow. Retain them and
report their effect. The optional near-core removal calculation is a labelled
diagnostic, not a replacement baseline.

## 7. Bounded local execution

If the newly preserved adapter has not yet been tested in this local environment,
run its focused reader/adapter tests:

```bat
python -m pytest -q tests\test_axisymmetric_comsol_mechanics.py
```

These test data handling and the adapter using synthetic inputs. They do not
constitute a COMSOL physical validation or a new reservoir simulation.

Then run one baseline diagnostic:

```bat
python scripts\validation\compare_axisymmetric_comsol_mechanics.py --config configs\verification\axisymmetric_mechanics_001.json --out results\verification\p1_a002_local_baseline_001
```

If that output directory already exists, choose a new run suffix. Investigate a
missing input or hash mismatch; do not change the expected source hash merely to
make the calculation proceed.

Do not launch the whole refinement/full-history matrix before this baseline has
been interpreted.

## 8. Evidence to inspect

| Output | Question it answers |
| --- | --- |
| `manifest.json` | Which code, parameters, input hashes and conventions were used, and what did execution cost? |
| `field_monitor_reconstruction.csv` | How well does the reconstructed field reproduce the independently exported pressure monitors? |
| `pressure_mapping_integrals.csv` | How closely does the cuboid representation preserve the reference pressure-volume integral? |
| `zz_comparison.csv` | Where, when and in which phase do strain residuals occur? |
| `kernel_warnings.json` and `kernel_alignment_probe.json` | Were numerical alignment warnings present, and are they interpretable? |
| `SUMMARY.md` and receiver figures | What is the overall result, with the underlying tables retained? |

Integral agreement alone does not ensure pointwise pressure-map accuracy or
strain accuracy. Examine reconstruction and strain residuals together.

Report absolute strain residuals in nanostrain, RMSE, maximum absolute residual
and phase/receiver patterns. Use signal-normalized errors only with an explicit
floor for small signals. Preserve both 19 h rows.

## 9. Criteria declared before interpretation

This first baseline is a diagnostic. A successful process exit means the
calculation completed; it is not a physical-accuracy acceptance decision.

- Invalid inputs, unsupported extrapolation, hash mismatch or nonfinite predictions
  are execution/data failures.
- Finite pressure reconstruction, mapping and strain discrepancies must be
  quantified, not removed through fitted scales or offsets.
- Final mechanical accuracy requires evidence that mapping and COMSOL numerical
  errors are sufficiently small for the intended use.
- The existing verification document proposes a numerical-error budget no larger
  than 10% of a declared observation standard deviation. That is a proposed
  project criterion, not a universal standard; it cannot be applied numerically
  until the observation/error model is specified.

This note intentionally does not invent an acceptance percentage after seeing a
residual.

## 10. Resource record

To fill after execution:

- Local machine/RAM: [record].
- Numerical calculation time `manifest.elapsed_s`: [record].
- Approximate total elapsed time, including plots: [record if observed].
- Memory observation: [record method and value, or not measured].
- Output-directory size: [record].
- Number of tiles, receivers and states: [record from manifest].
- Computer remained usable: [yes/no and explanation].
- Continue locally or use Palmetto: [decision and measured reason].

The current adapter's `elapsed_s` is recorded before plotting; it is not the
complete process time. The adapter does not measure peak memory. Kernel
construction is reused across time states, so extrapolate future cost by stage
rather than time-state count alone.

## 11. Results

Pending. Add actual metrics, files, warnings and resource observations here.
Do not substitute a previous diagnostic's result without identifying its version
and inputs.

## 12. Decision after the baseline

Select the next analysis from the observed evidence:

- Large pressure reconstruction or mapping discrepancy: inspect pressure transfer
  before attributing strain residuals to the mechanical kernel.
- Suspected Cartesian orientation effect: compare a second meridian with other
  settings fixed.
- Persistent strain discrepancy after adequate mapping refinement: examine COMSOL
  receiver mesh, numerical settings, remote boundaries and mechanical assumptions.
- Difference concentrated at initialization or the two 19 h states: inspect the
  corresponding export/study handoff.
- Excessive local cost for the required next experiment: use the measured
  bottleneck to prepare a suitable Palmetto job.

Change one source of numerical approximation at a time where possible. Do not
fit Young's modulus, Biot coefficient, geometry or a strain offset to conceal a
verification discrepancy.

## Sources

- [Existing comparison notes](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/docs/verification/axisymmetric_mechanics_001.md)
- [Pilot configuration](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/configs/verification/axisymmetric_mechanics_001.json)
- [Runner](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/scripts/validation/compare_axisymmetric_comsol_mechanics.py)
- [Comparison implementation](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/src/avant_model/verification/axisymmetric_mechanics.py)
- [Focused adapter tests](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/tests/test_axisymmetric_comsol_mechanics.py)

