# Paper 1: from a working model to a dependable interpretation method

Henry Arhin — working execution protocol, 10 December 2026

## Purpose

Develop and evaluate a reproducible semi-analytical workflow that connects transient reservoir pressure to shallow multicomponent strain, demonstrates selected parameter estimates, and helps a user decide when a simplified pressure load is adequate. This is a proposed scientific scope. The independent numerical comparisons and inverse experiments below remain to be completed.

The starting point is the existing analytical finite-cuboid response, FV pressure solver, pressure-transfer adapter, multistation observation definitions, inversion methods, and OED work. A small new exterior mechanical consistency suite has been executed and is included in `mechanical_checks/`. It extends checks already recorded in the earlier meeting demonstration. It does not run the active Windows repository or COMSOL.

## 1. Three examples that define the first paper

| Example | Reader's question | Controlled experiment | Evidence to release |
| --- | --- | --- | --- |
| A. Known pressure produces strain | Does the mechanical implementation give the intended response? | A uniformly pressurized cuboid; parent versus tiled source; derivative and surface checks; independent matched COMSOL mechanics | Configuration, numerical error table, component comparisons, source/version record |
| B. Pressure evolves and drives strain | How does injection and recovery become a strain history? | Homogeneous confined flow; one declared storage; distributed loading versus its volume mean through the same mechanics | Pressure maps, component histories, conservation/refinement/mapping evidence |
| C. Observations constrain selected quantities | What can the stated observations support? | A limited matching-model recovery followed by the simplified-loading comparison and withheld prediction | Parameter definitions, likelihood, recovery/trade-offs, uncertainty, independent prediction |

These three examples provide the minimum reusable foundation. A compact monitoring comparison and a bounded applicability sweep support the generality of the conclusions. They should follow a successful, interpretable Example C.

## 2. Fix one physical specification

Use an actual runnable configuration for the first project baseline. Record:

- Source version, entry command, package versions, run identifier, and random seed where applicable.
- Source center, semi-dimensions, orientation, loaded thickness, and physical versus computational domain boundaries.
- Drained E and nu, Biot alpha, hydraulic K or intrinsic k, viscosity if conversion is used, and storage definition.
- Injection rate history, shut-in time, total simulation time, initial state, and hydraulic/mechanical boundary conditions.
- Station coordinates, depth convention, measured tensor components, units, and point versus gauge-averaged observation support.
- Which quantities are fixed, inferred, or derived; physical bounds and prior information.

The first storage/loading experiment must use one explicit storage definition. `ConfinedFVSolver` accepts Ss; it does not establish how the caller derived it. The supplied pressure-to-strain adapter has no general displacement feedback into flow. Treat uniaxial storage as a declared reduced assumption and examine full feedback separately.

## 3. Example A: prescribed-pressure mechanics

The supplied runnable checks use an **illustrative**, non-field geometry: a=120 m, b=240 m, c=5 m, h=520 m, E=2 GPa, nu=0.25, alpha=0.8, and pressure change 1 MPa. They test surface, shallow, lateral, and exterior near-corner receiver points.

Observed consistency results are recorded in `mechanical_checks/kernel_consistency_report.json`:

- Uniform subdivision versus parent: maximum relative Frobenius strain difference 2.8242e-13.
- Strain versus the symmetric finite-difference displacement gradient: worst receiver's best relative difference across the fully reported step sweep 2.1759e-8.
- Surface traction in the unpressurized host: maximum magnitude 1.7678e-11 Pa; maximum ratio to local stress norm 1.2287e-14.

These results support the tested algebraic relations at the specified exterior points. They do not establish complete independent PDE verification, interior response, all corner alignments, heterogeneous elasticity, pressure transfer, parameter recovery, or field accuracy.

### Matched COMSOL comparison

Create a separate mechanical benchmark using the same cuboid, material values, load, and receiver locations. For the homogeneous analytical benchmark, give the source and host the same drained elastic constants. Use a stationary mechanical calculation with prescribed pressure change; the transient flow equation is not needed for this first comparison.

The target constitutive equation, with tensile-positive stress and strain, is

    sigma = C : epsilon - alpha * delta_p * I.

Set delta_p to the specified value in the source and zero in the host. Implement exactly one equivalent pressure-stress or eigenstrain loading term and inspect the equations to avoid applying it twice. A surface traction on an empty cavity would represent a different physical source.

Use a traction-free top, appropriate distant mechanical boundaries, and enough constraints to eliminate rigid-body motion. Increase lateral/bottom distances and refine the mesh until the compared station strains stabilize at the chosen accuracy. Account for any z-axis reversal and tensor shear convention when exporting components. Export the actual solution dataset produced by the benchmark.

**Output:** parent/tiled/COMSOL component comparison and mesh/domain error evidence. Internal consistency and independent numerical agreement are reported separately.

## 4. Example B: transient hydraulics and pressure transfer

Run injection and recovery with one set of hydraulic parameters and boundary conditions. Check mass conservation and time/grid refinement. Match the load-switch time exactly. Keep the source/well representation meaningful under refinement; a centered FV cell pressure is not automatically a grid-independent well pressure.

For a matched confined benchmark, ensure the hydraulically stored thickness and mechanically loaded thickness represent the same reservoir. The current adapter ties the horizontal FV domain to the cuboid dimensions. State whether those boundaries are physical reservoir limits or numerical truncation boundaries.

Evaluate the regional mean/gradient pressure reconstruction against conservative FV-to-tile averages and a refinement reference. An earlier isolated demonstration found negative reconstructed tile pressures despite nonnegative FV pressure. This is a pressure-transfer diagnostic for that example; it is not a diagnosis of the uninspected active run.

Record minimum/maximum pressure, the volume integral before/after transfer, and strain differences as the FV grid, pressure representation, and mechanical tiling are refined. Do not silently clip an undershoot. Conservative averaging is an alternative approximation whose effect on strain still requires refinement assessment.

For each time, define the uniform comparator by

    mean_delta_p = sum(V_j * delta_p_j) / sum(V_j).

Use the same geometry and kernel for distributed and mean loading. Each finite-cuboid kernel column already contains its finite source volume. Apply pressure changes, not cumulative sums of pressure changes. The equal pressure-volume integral is not generally equal injected fluid volume.

**Output:** selected pressure maps, multicomponent strain histories, and refinement/mapping results. Hold storage, boundaries, forcing, geometry, and mechanics constant in this forward comparison.

## 5. Example C: a limited inverse problem

Start with one lateral dimension and one conditional mechanical response amplitude. Hold depth, thickness, center, orientation, alpha, nu, and hydraulic quantities fixed initially. Treat this as a conditional recovery example. Add uncertain hydraulic parameters only when the first example is interpretable; doing so may be a later bounded extension.

If interpreting the amplitude as a material modulus, account for any physical dependence of storage on that modulus. Do not silently change E in the strain operator while keeping a derived Ss(E) inconsistent. A free dimensionless mechanical amplitude at fixed hydraulic storage is a conditional response parameter.

### Define what joint inference means

A genuine joint likelihood includes both pressure and strain observations and their corresponding observation operators. Using measured pressure as a prescribed mechanical load is a conditional strain interpretation; it is not automatically joint inference.

For the principal loading-only comparison, both models may use the same hydraulic pressure prediction at wells, while differing in the pressure representation supplied to mechanics:

    p_t(theta) = T(theta) p_h(theta)
    F_D(theta) = [H_p p_h(theta); G(theta) p_t(theta)]
    F_U(theta) = [H_p p_h(theta); G(theta) 1 mean_p_t(theta)].

Here p_h is the hydraulic-grid pressure-change vector, T transfers it to mechanical-tile pressures p_t, and mean_p_t is their volume-weighted mean. H_p acts on the hydraulic representation; G acts on the mechanical tiles. Their vector sizes need not match.

This defines a controlled mechanical-loading approximation. It does not claim the hydraulic pressure is spatially uniform. Use consistent information, priors, and observation errors in both inversions. In the initial fixed-hydraulics example, pressure may constrain geometry if the hydraulic domain changes with that geometry; otherwise acknowledge which observations constrain which quantities.

Recompute geometry-dependent hydraulics, mapping, volumes, and kernels for each candidate when required. Keep every receiver in the supported exterior domain throughout the parameter bounds.

### Execution order

1. Fit noiseless matching-model data from several starting points; inspect degeneracies and bounds.
2. Add declared errors and repeat matching-model recovery.
3. Predict stations or time blocks excluded from fitting.
4. Fit the identical observations with uniform mechanical loading.
5. Diagnose parameter compensation, uncertainty, and withheld prediction.
6. Use PyDREAM for selected representative posterior calculations after the forward and deterministic comparisons behave correctly.

Repeated noise realizations are needed for systematic-bias and interval-coverage claims. Matching-model recovery is an inference baseline, not independent forward-model verification. Field data support prediction and consistency with independent information; their true material parameters usually are not known.

## 6. Monitoring and applicability

First compare the reference arrangement with the existing OED-selected arrangement at comparable measurement capability and cost. Inspect the current OED objective before interpreting it. Evaluate on conditions excluded from design selection, and allow each competing model to fit before assessing distinguishability.

Begin an applicability sweep with a diffusion ratio D_h*t_inj/L^2 and one source-receiver geometry ratio. Report noise and other fixed assumptions. Expand only where a result motivates a further test.

Classify outcomes separately: adequate within stated criteria; detectably inadequate; acceptable calibration with known synthetic parameter error; failed independent prediction; insufficient information under the matching model. These outcomes should not be forced into a predetermined positive conclusion.

## 7. Accuracy and completion criteria

Choose error budgets before interpreting the main inverse result. Report both absolute and appropriately normalized numerical discrepancies. Near-zero strain components require an absolute scale or observation-error normalization. The strict algebraic tolerances in Example A are not field-accuracy criteria.

A suggested refinement assessment uses observation-error units and checks whether further refinement changes estimates or withheld predictions materially. The actual observational uncertainty and acceptable engineering prediction error must be specified for the intended application.

Paper-level completion evidence:

- At least one independently checked mechanical reference and a documented hydraulic/mapping reference.
- A reproducible transient interpretation example.
- Selected recoverable quantities and honest uncertainty/trade-offs.
- Evidence-supported limits on the loading approximation.
- One useful monitoring comparison evaluated independently.
- Three runnable examples, complete figure scripts, declared assumptions, and measured computational cost.

## 8. Manuscript written alongside the experiments

1. **Introduction:** established shallow-strain capability, remaining practical interpretation question, and the tested contribution.
2. **Framework:** physics, pressure representation, mechanics, observations, and conditional/joint parameter definitions.
3. **Verification:** Example A and hydraulic/transfer evidence.
4. **Interpretation demonstration:** Example B and successful Example C with independent prediction.
5. **Applicability:** loading comparison and focused monitoring experiment.
6. **Discussion:** mechanism, engineering use, limitations, and relationship to numerical models.
7. **Conclusions and reproducibility:** answer the questions supported by the results and provide the examples.

For each figure, write: question, controlled comparison, result, interpretation, and limitation. Draft methods while implementing them. Write conclusions after the results exist.

## 9. Immediate work sessions

1. Adopt the mechanical consistency example as a recorded check; compare its source hash with the intended current kernel.
2. Complete the active baseline specification using the configuration and actual entry script.
3. Build the matched prescribed-pressure COMSOL mechanical case.
4. Complete hydraulic and pressure-transfer refinement for Example B.
5. Make the first pressure/strain explanatory figure and its caption.
6. Establish limited matching-model recovery before the simplified-loading inversion.

These are completion-ordered work sessions, not fixed calendar-day promises. Keep a short restart note containing the current question, last successful command, output location, unresolved issue, and next action.

## Selected predecessors

- [Murdoch et al. (2023), Using the shallow strain tensor to characterize deep geologic reservoirs](https://doi.org/10.1029/2022WR032920): direct group predecessor; Sections 3.2–3.4 compare uniform-pressure analytical interpretations with numerical pressure calculations. Paper 1 should explain conditions supporting and limiting such interpretation.
- [Wangen and Halvorsen (2020), A three-dimensional analytical solution for reservoir expansion, surface uplift and caprock stress due to pressurized reservoirs](https://doi.org/10.1007/s11004-019-09821-9): spatial pressure superposition and deformation-scale effects already have analytical precedents. The proposed advance needs to be established through its interpretation evidence and applicability, not by claiming superposition itself is new.

The proposed scope builds on these studies. It does not guarantee novelty or journal acceptance before the experiments and complete closest-study comparison.
