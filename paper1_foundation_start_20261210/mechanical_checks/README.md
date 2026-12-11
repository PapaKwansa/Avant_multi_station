# First mechanical consistency example for Paper 1

This example extends existing exterior checks with surface and lateral receivers, depth subdivision, and a free-surface traction check. It uses the user's previously supplied finite-cuboid formulas unchanged. The module was copied from the isolated transcription already used for the 10 December 2026 meeting demonstration.

These are **illustrative inputs**, not measured Avant properties or field station coordinates:

- Source semi-dimensions: 120 m, 240 m, 5 m; center depth: 520 m.
- Drained Young's modulus: 2 GPa; Poisson ratio: 0.25; Biot coefficient: 0.8.
- Uniform pressure change: 1 MPa.
- Exterior receivers include the surface, 30 m depth, lateral reservoir-depth location, and a location near but outside a source corner.

## Checks and observed results

| Check | Result |
| --- | --- |
| Uniform load on subdivisions versus one parent cuboid | Maximum relative Frobenius error 2.8242e-13 |
| Analytical strain versus symmetrized finite-difference gradient of displacement | Worst receiver's best relative Frobenius error across the reported step sweep: 2.1759e-8 |
| Traction at the free surface in the unpressurized host | Maximum traction magnitude 1.7678e-11 Pa; maximum ratio to local stress norm 1.2287e-14 |

The final run produced no runtime warnings. Horizontal subdivisions extend through 8 by 8, with separate 4 by 4 by 2 and 4 by 4 by 4 depth-subdivision checks. The finite-difference step sweep is 1, 0.3, 0.1, 0.03, 0.01, and 0.003 m. A second-order forward derivative is used for depth at the free surface, so displacement is not evaluated above the physical surface. All other derivatives use centered differences.

Absolute strain errors, per-receiver results, thresholds, source hash, versions, and complete step sweeps are in the JSON report. The reported tolerances are numerical consistency tolerances for these smooth cases; they are not sensor-error or field-accuracy acceptance criteria.

## Run

From this directory, with Python and NumPy installed:

```bash
python run_kernel_consistency_checks.py
```

To select a different current mechanics module explicitly:

```bash
python run_kernel_consistency_checks.py --module PATH_TO_MULTI_STATION_STRAIN.py
```

## What this evidence supports

At the tested exterior points, the supplied formulas are mutually consistent with finite-cuboid subdivision, the displacement-to-strain relation, and zero free-surface traction. This is a concrete first verification example that another researcher can reproduce.

It does not independently establish the complete governing PDE solution, interior/self-cell response, arbitrary receiver alignments, heterogeneous elasticity, pressure remapping, hydraulic evolution, two-way coupling, parameter recovery, or field accuracy. A matched independent COMSOL comparison remains separate work. The original `V0` function is retained but is not used by the tested displacement/strain path.
