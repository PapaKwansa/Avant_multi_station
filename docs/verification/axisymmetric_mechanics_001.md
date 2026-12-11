# Axisymmetric COMSOL -> analytical mechanics: fixed-parameter ZZ pilot

## Purpose and scope

This additive adapter closes the first mechanical-comparison gap. It uses exported
COMSOL **pressure change**, reconstructs its spatial distribution, averages it over
Cartesian cuboids, and calls the existing `multi_station_strain.strain` function.
The comparison outputs are the independently exported COMSOL shallow ZZ strains.
No hydraulic solve, parameter estimation, strain-offset fit, amplitude fit, or
replacement analytical solution is involved. This is a selected-state diagnostic,
not certification of convergence, all tensor components, M1, or field validity.

The existing kernel, rotation/coordinate modules, Larry benchmarks, FV solvers,
and inversion code are not changed. The runner checks the normalized Git blob of
the installed kernel against `72abc30ad6ec9af972090592b04e2ab6373e132e`.
A mismatch requires source review; do not bypass it merely to run the command.

## Inputs (existing case folder)

`datasets/comsol/axisymmetric_theis_001/raw/` contains:

- `monitors/pressure_injection.csv`, `pressure_recovery.csv`: absolute pressure, Pa.
- `monitors/shallow_strain_injection.csv`, `shallow_strain_recovery.csv`: raw strain.
- `pressure_fields/horizon_pressure_field_injection.csv`,
  `horizon_pressure_field_recovery.csv`: pressure change `vf_dp`, Pa.

The field is already a change from hydrostatic pressure: it is NOT baseline
subtracted again. Native field time headers lack units, so the configuration must
explicitly declare hours; times are checked against the monitor exports in hours.
Coordinates are metres. The field is a 2D r,z sample set, not the original FE mesh.

## Configured physical experiment

- Radius 5000 m; pressure-free core radius 0.75 m.
- Pressure-loaded horizon from elevation -530 to -525 m.
- Analytical source center depth 527.5 m and half thickness 2.5 m.
- Homogeneous E = 8e9 Pa, nu = 0.25, pressure-loading alpha = 0.9.
- Receiver depth 30 m below a surface at z = 0.
- One-way pressure loading and quasistatic elasticity.

These properties come from the agreed model setup, not an inference from the CSV.
Do not replace them with the older Larry geometry (h=522.5 m, alpha=0.7).

The radial observation positions are the existing eight benchmark positions.
For **ZZ only**, all may be evaluated on one common meridian in a circularly
symmetric reference. This is NOT a relocation of real field stations or a Cartesian
strain transformation. A finite Cartesian tiling weakly breaks that symmetry;
the meridian-rotation check measures that approximation. Other components require
explicit tensor transformation and a sign convention for vertical shear.

## Numerical map

1. Parse finite, uniquely identified data; reject duplicate headers/coordinates,
   missing states, wrong pressure units, bad geometry and inconsistent times.
2. Reconstruct each exported pressure field with physical-coordinate Delaunay
   piecewise-linear interpolation in r,z. This is NOT COMSOL's FE interpolant.
   The pressure-monitor comparison quantifies this reconstruction difference.
3. Form geometry-controlled graded Cartesian tiles covering the complete disk.
   The mesh is generated from geometry, not fitted to observed strains.
4. At tensor Gauss points use r=sqrt(x*x+y*y), COMSOL z negative downward, and
   evaluate pressure only in the physical annulus. Zero pressure is used ONLY
   in the excluded core and outside the disk; no extrapolation inside is allowed.
5. Average pressure with Cartesian volume weights. Do NOT multiply by 2*pi*r.
   Boundary-intersecting tiles use a partial-volume constant-pressure approximation;
   this requires refinement. Do not describe the discrete disk as exact.
6. Evaluate the unchanged cuboid response to 1 Pa. Multiply its ns/Pa responses
   by tile pressure. Do NOT multiply the kernel by tile volume again.
7. Compare raw ZZ values with raw COMSOL values at exact saved states. Both 19 h
   states are retained. There is no interpolation in time or reset at shut-in.

The radial volume integral of the linear reconstruction uses the axisymmetric
Jacobian 2*pi*r. An independent integral of the Cartesian tile means is compared
with it. This integral check does not replace a pointwise map check or prove FE
solution accuracy. Mapping into one vertical cuboid layer is also an approximation;
`--z-layers 2` is available to test it.

## Commands (Windows Anaconda Prompt, repository root)

No new environment or package installation is requested. Keep the working vrugt.

```bat
python -m pytest -q tests\test_axisymmetric_comsol_mechanics.py

python scripts\validation\compare_axisymmetric_comsol_mechanics.py --config configs\verification\axisymmetric_mechanics_001.json --out results\verification\axisym_mechanics_pilot_001
```

Use a new output directory for every run. Existing directories are refused.
The pilot has eight phase/time states: injection 0, 1, 19 h; recovery 19, 19.5,
24, 48, 96 h. Lines in the PNG/SVG figures connect these samples for readability;
they are not a dense time-history solution. No file labelled as an inversion result
is created.

Sensitivity runs (change one source of approximation at a time):

```bat
python scripts\validation\compare_axisymmetric_comsol_mechanics.py --min-edge-m 50 --growth 0.35 --out results\verification\axisym_mechanics_medium_001
python scripts\validation\compare_axisymmetric_comsol_mechanics.py --min-edge-m 25 --growth 0.25 --out results\verification\axisym_mechanics_fine_001
python scripts\validation\compare_axisymmetric_comsol_mechanics.py --min-edge-m 25 --growth 0.25 --xy-order 6 --out results\verification\axisym_mechanics_q6_001
python scripts\validation\compare_axisymmetric_comsol_mechanics.py --min-edge-m 25 --growth 0.25 --z-layers 2 --out results\verification\axisym_mechanics_z2_001
python scripts\validation\compare_axisymmetric_comsol_mechanics.py --min-edge-m 25 --growth 0.25 --meridian-deg 41 --out results\verification\axisym_mechanics_phi41_001
```

These are graded-grid sensitivity checks, NOT a Richardson/GCI sequence with a
single known uniform refinement ratio. Do not report a formal convergence order
from them. A smaller residual against COMSOL on a coarser grid is not a reason to
select that grid: numerical and model differences can cancel.

## Warnings and safety

The old arctangent expression can form a finite/zero ratio at aligned corners.
The adapter records each warning with tile/receiver context and emits a summary;
it does not globally ignore warnings. Invalid/overflow warnings or nonfinite final
tensors fail the run. The kernel is not replaced with atan2: it has different
branch behavior. A separate exact-alignment/two-sided-limit diagnostic is saved.
That diagnostic covers a representative configuration, not every possible geometry.

The exported near-well initial pressure and 19 h field mismatch remain unchanged.
An auxiliary calculation removes loading at r<10 m ONLY to report its contribution.
It is not used as the baseline prediction and is not a claim that all pressure
inside 10 m is erroneous. Both endpoint predictions permit a direct estimate of
the actual handoff difference at receivers.

## Outputs

- `zz_comparison.csv`: predictions, observations, residuals, phase and time.
- `field_monitor_reconstruction.csv`: independent linear sampling versus gauges.
- `pressure_mapping_integrals.csv`: two pressure-volume integral evaluations.
- `tiles.csv`, `mapping_and_kernel.npz`: geometric and numerical map evidence.
- `kernel_warnings.json`, `kernel_alignment_probe.json`: warning evidence.
- `manifest.json`: raw-file hashes, config, numerical choices, kernel hash,
  code hash, Python/libraries/platform, Git commit/status when available.
- `SUMMARY.md`, `figures/*.png`, `figures/*.svg`.

A successful process exit means computation and safety checks completed. It does
NOT mean the residuals are acceptable. The manifest deliberately says
`completed_diagnostic`, not `validated` or `passed_physics`.

## Interpretation and remaining work

The analytical kernel represents a half-space; the COMSOL model has finite side
and bottom boundaries. Compare receiver mesh/tolerance refinement and remote
boundary sensitivity before assigning a persistent difference to either code.
The loading map also needs tests at additional times and all supported tensor
components. Do not fit alpha/E, gamma, depth or pressure scaling to hide a known
mismatch in this forward verification stage.

After mechanical verification, replace COMSOL pressure with the ACTUAL M1 hydraulic
solver, test the integrated forward model, and only then interpret joint inversion.
A first independent homogeneous inverse test estimates log10(K), log10(Ss) with
forcing/geometry/mechanics fixed. Nine-parameter contrast/geometry recovery needs
appropriate non-axisymmetric independent evidence. The no-contrast experiment
cannot identify a nonexistent rectangular conductivity contrast.

## Testing and provenance of this delivery

The add-on's 37 tests and six actual-data diagnostic calculations were executed in
the preparation environment (Python 3.13.5). The source was parsed with Python 3.9
grammar, but this delivery has not yet been executed in the user's Windows Python
3.9 environment. The user's separate 99-test baseline is not a claim that those
99 tests were rerun here. The current local branch has not been changed remotely.

Public primary references for numerical practice:
- NumPy arctan: https://numpy.org/doc/stable/reference/generated/numpy.arctan.html
- NumPy arctan2: https://numpy.org/doc/stable/reference/generated/numpy.arctan2.html
- NASA verification: https://www.grc.nasa.gov/www/wind/valid/tutorial/verassess.html
- pytest warning capture: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
