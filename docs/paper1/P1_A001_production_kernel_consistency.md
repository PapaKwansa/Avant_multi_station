# P1-A001: consistency of the production cuboid mechanics implementation

**Status:** completed locally; all specified internal checks passed.

**Evidence basis:** Henry's supplied terminal command and JSON summary, together
with inspection of the committed check runner and production module. The complete
new production JSON has not been supplied for this note; retain it as the primary
run artifact and use it for the source byte hash, software versions, timestamp
and individual receiver/step results.

## 1. Scientific question

Does the production analytical mechanics implementation behave consistently
under source subdivision, numerical differentiation of displacement, and the
traction-free surface condition at selected exterior receivers?

## 2. Why this analysis is needed

Paper 1 will use superposed finite-cuboid responses to translate pressure loading
into strain. Before interpreting the effect of spatial pressure representations
or conducting inversion, we need evidence that the implementation handles
subdivision, strain construction and the free surface consistently.

These checks can detect implementation or coordinate-handling problems cheaply
on the local computer. They are not an independent solution of the governing
boundary-value problem.

## 3. Why these methods were chosen

### A. Uniform-pressure source subdivision

A cuboid is partitioned into smaller cuboids, all assigned the same pressure
change. Their strain tensors are summed and compared with the unsplit source.

For this linear superposition calculation, the partition should preserve the
result, apart from numerical roundoff. The comparison tests tiling, source
dimensions, lateral offsets, source depths and the shared free-surface reference.
Each finite-cuboid kernel already includes its source-volume integration; the
response must not be multiplied by tile volume a second time.

This test does not evaluate transfer of a spatially varying FV or COMSOL pressure
field to the mechanical tiles. A common error in the underlying kernel could
also affect both sides.

### B. Strain from displacement derivatives

The displacement Jacobian is estimated numerically and symmetrized:

`epsilon_FD = 0.5 * (grad(u)_FD + grad(u)_FD.T)`.

It is compared with the analytical strain tensor. Central differences are used
where the stencil remains in the domain. At the free surface, the vertical
derivative uses a second-order one-sided stencil so no evaluation is made above
the physical half-space.

Six step sizes are retained because truncation error and cancellation/roundoff
compete. The summary statistic is:

`max_over_receivers(min_over_tested_steps(relative_Frobenius_error))`.

It is therefore the worst receiver's best tested step, not the largest error
over every step. Keep the full step sweep available; this single statistic does
not establish a formal convergence order.

### C. Free-surface traction

At three surface points outside the pressurized region, form isotropic elastic
stress from strain and compute the traction vector on the free surface.

The receiver pressure change is zero at those locations, so the stress
calculation has no local pressure-change term. A traction-free boundary requires
the traction to vanish. The test reports both its absolute norm and its norm
relative to the local stress tensor.

This checks selected surface locations; it does not verify interior equilibrium
or source-interface behavior.

## 4. Declared illustrative inputs

These are verification inputs, not inferred North Avant field properties.

| Quantity | Value |
| --- | --- |
| Cuboid semi-dimensions a, b, c | 120 m, 240 m, 5 m |
| Source center depth h | 520 m |
| Full cuboid dimensions | 240 m x 480 m x 10 m |
| Young's modulus E | 2.0e9 Pa |
| Poisson's ratio nu | 0.25 |
| Biot loading coefficient alpha | 0.8 |
| Prescribed pressure change | 1.0e6 Pa |
| Vertical convention | Depth positive downward from the original free surface |
| Strain convention | Dimensionless tensor strain; nanostrain for selected residual reporting |

Exterior receivers, in metres:

- Surface: (83, -71, 0).
- Shallow: (83, -71, 30).
- Lateral near reservoir depth: (367, 89, 517).
- Exterior near a source corner: (-126.3, 247.8, 531.2).

Source partitions: (1,1,1), (2,2,1), (4,4,1), (8,8,1), (4,4,2), (4,4,4).

Finite-difference steps: 1, 0.3, 0.1, 0.03, 0.01 and 0.003 m.

Surface-traction points: (83,-71,0), (367,89,0), (-222.7,318.1,0).

## 5. Implementation and provenance

Reported checkout at execution:

`bed2e2e439e01337cc24c8a933c0ce405c8f7928`,
branch `feature/paper1-foundation`.

Selected production module:

`src/avant_model/model/multi_station_strain.py`.

The corresponding committed Git blob is
`72abc30ad6ec9af972090592b04e2ab6373e132e`.
This Git object identifier is not the raw-file SHA-256 stored in the run report.
Use the complete report's `source_module` and `source_sha256` for the selected
local file's provenance.

Command, from the repository root in Windows Anaconda Prompt:

```bat
python paper1_foundation_start_20261210\mechanical_checks\run_kernel_consistency_checks.py --module src\avant_model\model\multi_station_strain.py --output paper1_foundation_start_20261210\kernel_consistency_production_local.json
```

Primary output:

`paper1_foundation_start_20261210/kernel_consistency_production_local.json`.

**Metadata qualification:** the current runner writes a generic provenance
sentence describing an isolated transcription, even when `--module` selects the
production file. That sentence is stale for this run. The explicit command and
the dynamically recorded source path/hash identify the selected implementation.
Preserve the original report; correct the generic wording in a separate future
metadata change rather than silently changing a historical artifact.

## 6. Pre-existing numerical criteria and reported results

| Check | Criterion in the runner | Reported result | Outcome |
| --- | --- | --- | --- |
| Maximum relative Frobenius tiling error | <= 1.0e-8 | 2.7415776022287415e-13 | Pass |
| Worst receiver's best-step relative FD error | <= 2.0e-6 | 2.1437352106011184e-08 | Pass |
| Maximum traction/local-stress norm ratio | <= 1.0e-10 | 1.228658072422417e-14 | Pass |
| Maximum absolute traction norm | Reported diagnostic; no separate absolute criterion | 1.7678303265711293e-11 Pa | Reported |

The console also reports `all_passed: true`.

These tolerances were defined in the runner for the selected smooth numerical
examples. They are not sensor-error thresholds or engineering-accuracy limits.

## 7. Interpretation

The production cuboid mechanics implementation passed the specified exterior
consistency checks. Uniform-pressure subdivision preserved the strain response;
the analytical strain agreed with numerical displacement derivatives at a
suitable tested step for each receiver; and the traction-free condition was
satisfied at the selected surface locations.

This supports proceeding to an independent pressure-driven mechanical
comparison. It does not establish:

- Accuracy of transfer of spatially varying pressure to cuboids.
- Correctness of the transient hydraulic solver or a specific-storage closure.
- Two-way hydromechanical coupling or interior volumetric-strain response.
- Agreement with COMSOL under matched physical and numerical conditions.
- Recoverability of parameters, uncertainty calibration or field validity.

## 8. Resource record and next decision

Execution environment: Henry's local Windows computer, existing `vrugt`
environment.

Actual Python and NumPy versions and UTC generation time: recorded by the runner
in the complete JSON; not supplied in the console summary used here.

Runtime and peak memory: not measured by this check runner and not provided in
the transcript. Do not invent them.

Decision: proceed locally to P1-A002, the existing COMSOL-pressure-to-analytical-ZZ
diagnostic. No resource-based need for Palmetto has been established by P1-A001.

## 9. Suggested manuscript wording

The production finite-cuboid mechanics implementation was subjected to exterior
consistency checks using a prescribed uniform pressure change. Subdivision of the
source preserved the predicted strain to a maximum relative Frobenius difference
of 2.74e-13. Numerical differentiation of the displacement field agreed with the
analytical strain, with a worst-receiver best-step relative difference of
2.14e-8 over the tested finite-difference steps. The maximum traction magnitude at
the selected free-surface points was 1.77e-11 Pa. These checks establish bounded
internal consistency and precede independent mechanical and hydraulic
comparisons.

## Sources

- Henry's reported local production command and output in this conversation.
- [Check runner](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/paper1_foundation_start_20261210/mechanical_checks/run_kernel_consistency_checks.py)
- [Production mechanics module](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/src/avant_model/model/multi_station_strain.py)

