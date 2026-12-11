# Paper 1 foundation starter

This package makes the constructive Paper 1 direction executable. It contains an input-ready LaTeX proposal section, a detailed experiment protocol, and a small mechanical consistency example that has actually been run.

## Start here

1. Read `PAPER1_EXECUTION.md` for the three demonstration cases, COMSOL comparison, inference definitions, and completion evidence.
2. Use `paper1_foundation_plan.tex` in the intended Paper 1 section of your proposal. It is a fragment for the existing main document, not a standalone document. Its citation keys are `Murdoch2023` and `WangenHalvorsen2020`; use the maintained bibliography or merge the accompanying entries by DOI.
3. Read `mechanical_checks/README.md` to distinguish the completed illustrative checks from planned independent numerical and inverse comparisons.

## Run the completed consistency example

In an environment with Python and NumPy, from the extracted package folder:

```bash
python mechanical_checks/run_kernel_consistency_checks.py
```

To check your current mechanics module explicitly, provide its path and choose a separate output:

```bash
python mechanical_checks/run_kernel_consistency_checks.py --module PATH_TO_MULTI_STATION_STRAIN.py --output current_kernel_checks.json
```

The script evaluates the mechanics module you select; it does not edit that module. The default example uses the included unchanged transcription of the previously supplied analytical expressions. The default output is `mechanical_checks/kernel_consistency_report.json`; rerunning refreshes that generated report.

## Status

The exterior subdivision, displacement-gradient, and free-surface checks have been executed for declared illustrative inputs. No active AVANT project configuration, COMSOL model, PFLOTRAN input, field calibration, or production repository is changed by this package. The report contains the full finite-difference step sweep, absolute and relative errors, tolerances, source hash, and software versions.

Next computational step: establish the active baseline specification and complete the matched prescribed-pressure COMSOL mechanical benchmark, then the hydraulic/pressure-transfer example.
