# December 2026 manuscript and software release: bounded evidence gates

December is a delivery target, not evidence that a verification gate has passed.
Freeze scope before adding another model generation or inversion package. Release
claims must follow completed evidence; no date guarantees acceptance of a paper.

## Primary release scope

A reproducible pressure-to-strain forward model, independent hydraulic and
mechanical verification, and a clearly scoped parameter-recovery experiment.
Retain broader nine-parameter and OED features, but label evidence levels honestly:
unit-tested, same-model synthetic, independent numerical benchmark, or field tested.
A homogeneous axisymmetric run is not validation of heterogeneous orientation.

## Gate 1: software and data contracts

- Preserve the existing analytical kernel and passing regression baseline.
- Add reader tests for units, phase identity, coordinate signs, duplicate channels,
  invalid values, saved times and exact raw-file hashes.
- Keep the two 19 h fields separate. State the near-source initialization issue.
- Maintain one production source tree, small CLI scripts, separate config/docs/tests.
- Never use git add . or destructive cleanup to hide untracked work. Select files.

Exit evidence: data manifest, immutable raw artifact, baseline/new test logs,
config/source revision and a reproducible read-only intake run.

## Gate 2: numerical and mechanical verification

- At fixed known parameters, compare analytical strain driven by COMSOL pressure.
- Refine pressure quadrature, Cartesian tiles, vertical layers, loading extent and
  rotation of the discrete map independently. Include exact zero/linear scaling,
  partition-superposition, finite tensor and warning-limit checks.
- Independently refine COMSOL receiver mesh and time controls; test remote mechanical
  boundaries against the analytical half-space. Verify actual source flux and balance.
- Continue FV spatial, time, source and outer-boundary studies; explicitly test M1,
  not only the standalone benchmark implementation.

Set accuracy criteria BEFORE inversion. Proposed engineering criterion: accumulated
forward numerical uncertainty should be at most 10% of the declared observation
standard deviation for the channels used in the likelihood (with max and RMS
checks). This is a proposed budget, not a physical standard. For deterministic
benchmarks with no noise, report absolute and signal-normalized errors and define
an absolute floor; never divide by a near-zero signal. Do not fit physical
parameters to compensate for discretization or boundary error.

Exit evidence: convergence/sensitivity tables, conserved quantities, reference
comparisons, all supported tensor-component residuals, and an explicit error budget.
A remaining discrepancy is investigated and documented, not suppressed.

## Gate 3: independent inverse recovery

- First estimate log10(K) and log10(Ss); keep Q, geometry, depth and mechanics fixed.
- Evaluate the actual forward model at truth BEFORE optimization.
- Use COMSOL-generated data, initially without added noise; compare multiple starts.
- Inspect sensitivities/singular values, correlations and profile likelihoods.
- Hold out complete stations or time windows, not random neighboring time points.
- Add a declared noise model; assess pressure-only, strain-only and joint inference.
- For uncertainty, run repeated noise realizations and report coverage/bias, not
  merely one posterior mean close to truth. Account for temporal/channel correlation.
- A nine-parameter claim needs a matching independent conductivity-contrast case.
  If unavailable by scope freeze, label that path exploratory rather than overclaim.

Exit evidence: recovered parameters, objective values, identifiability diagnostics,
held-out prediction, uncertainty calibration and documented numerical-error effects.

## Gate 4: manuscript and release engineering

Write methods NOW: equations, one-way effective storage, geometry/source,
coordinate conventions, raw export layout, numerical tolerances, and test hierarchy.
Write numerical results from frozen tables; distinguish exact analytical solution,
finite-volume approximation, COMSOL model, and inverse assumptions.

Manuscript minimum: model diagram, governing equations, hydraulic comparisons,
mechanical component residuals, convergence/sensitivity tables, inverse recovery,
limitations, and data/software availability. A simulated benchmark is verification
and numerical validation evidence, not validation of real North Avant geology.

Software minimum: installation from a clean checkout, supported Python/dependency
matrix (preserve the 3.9 research baseline, but certify the public release on a maintained Python version), automated tests,
non-editable installed-wheel smoke test, Windows instructions, one minimal example,
CLI help, data manifest/download procedure, documented known limitations, an
appropriate author-approved license, CITATION.cff, versioned release and archived
code/data identifiers. Do not distribute private credentials or unreviewed raw data.

Prefer maintained paths:
  src/avant_model/verification
  scripts/validation
  configs/verification
  tests
  docs/verification
  datasets/comsol/<case>/raw and metadata
  results/verification/<unique-run-id>

Raw field files remain immutable data artifacts; generated results do not belong
in source commits. Inventory old ZIPs and patch files before archiving; moving
untracked material into an ignored folder is not a backup. Preserve current working
analysis entry points until replacements are regression tested.

Reference:
https://www.grc.nasa.gov/www/wind/valid/tutorial/verassess.html
https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/
https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files

Python 3.9 reached upstream end of life on 2025-10-31. Keep vrugt intact for
reproduction; use a separate supported-runtime clean installation for release
certification rather than upgrading the working environment in place.
Reference: https://devguide.python.org/versions/
