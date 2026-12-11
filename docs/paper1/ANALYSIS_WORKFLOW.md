# Paper 1: analysis and documentation workflow

## Working agreement

Start each new analysis on Henry's local Windows computer in the existing
`vrugt` environment. Use Palmetto when a measured pilot and the planned workload
show that local runtime, memory, output storage, or repeated evaluations make
cluster execution useful. A completed local check does not automatically trigger
a cluster run.

Use the same scientific implementation and configuration in both environments.
Moving a calculation to Palmetto changes execution resources; it does not change
the physical model, error criteria, observations, or intended interpretation.

## Current evidence

| Analysis | Status | Evidence |
| --- | --- | --- |
| P1-A001: production mechanics consistency | Completed locally; bounded internal checks passed | User-reported production command and JSON summary; preserve the complete local JSON |
| P1-A002: COMSOL pressure to analytical shallow ZZ strain | Planned local diagnostic | Existing committed adapter, configuration and documentation; no new result claimed |

The source/configuration checkpoint is commit
`bed2e2e439e01337cc24c8a933c0ce405c8f7928` on
`feature/paper1-foundation`. Henry's console confirms it was pushed to
`origin/feature/paper1-foundation`. The complete P1-A001 production report was
generated afterward and needs its own commit.

## One short note for every analysis

Before executing, record:

1. **Question:** the exact uncertainty the analysis will resolve.
2. **Reason:** why this question matters for the model and Paper 1, and why it is
   the useful next step.
3. **Method choice:** why the selected comparison can answer the question.
4. **Controls:** what stays fixed and what changes; what alternative explanations
   the design can or cannot separate.
5. **Inputs and assumptions:** geometry, units, coordinates, source/loading,
   observation definitions, initial/boundary conditions and data provenance.
6. **Evidence criteria:** numerical checks or diagnostic metrics declared before
   interpreting the outcome.
7. **Execution:** command, configuration, source version, output directory and
   local resource plan.

After executing, add:

8. **Results:** measured quantities and discrepancies, with links to the full
   report and relevant outputs.
9. **Interpretation:** what the result supports, what it does not establish, and
   whether it changes the next experiment.
10. **Resources and next decision:** measured runtime, memory if measured, output
    size, machine usability and the reason to remain local or use Palmetto.

A note can be concise. Do not replace the scientific explanation with a list of
commands, or present a planned analysis as a completed result.

## Resource decisions

Use a representative local pilot to establish cost. Record whether a duration is
total elapsed time, a timed computation stage, or a rough observation. Record peak
memory as unknown when it was not measured; do not infer it from the absence of a
crash.

For P1-A002, the existing `manifest.json` records `elapsed_s` after numerical
calculation and before figure creation. It does not record peak memory or the
complete end-to-end runtime. Record approximate start/finish time separately if
needed and observe the Python process and overall available memory in Windows
Task Manager. Label such a memory observation as manual, not a sampled process
peak.

Remain local while the calculation fits available resources and the required
turnaround, without making the computer unusable. Consider Palmetto when:

- A representative run or its required refinement exceeds available memory or
  storage.
- The estimated ensemble, repeated recovery or MCMC workload exceeds the local
  time budget.
- Many genuinely independent tasks can be run efficiently in parallel.
- Local execution would substantially interfere with writing and normal work.

These are practical decisions, not fixed scientific thresholds. Include cluster
queue/setup time, transfer requirements and available resources in the comparison.

Estimate repeated-work cost from measured evaluation cost and the actual number
of evaluations. Separate reusable setup from per-case work. In the pressure-to-
strain adapter, the kernel is built once and reused across selected time states,
so multiplying an eight-state runtime by the ratio of time-state counts is not
generally a valid full-history estimate. Increasing tile resolution can also
change cost much more than adding time states.

## Versioning and results

- Commit the experiment note and configuration before a new substantive run when
  practical.
- Use a new output directory for each run. Preserve failed or discrepant runs
  that affect the scientific interpretation.
- Commit the completed note and compact verification evidence afterward.
- Keep large fields and chains in research storage and record their locations and
  hashes. The repository's ignored `results/` directory is not protected by a
  source-code commit.
- Keep the existing analytical implementation authoritative in
  `src/avant_model/`; avoid a second evolving copy in the starter folder.
- Before an eventual Palmetto campaign, use an identified commit and verify that
  the imported Python package comes from the intended checkout.

## Fill-in template

### Analysis ID and title
Status: planned / running / completed / interpreted / blocked

### Scientific question and Paper 1 connection
[What will we learn, and how will it support the paper?]

### Why this method and why now?
[Explain why this comparison is informative and which uncertainties it controls.]

### Hypothesis or expected numerical behavior
[An expectation to test, not a predetermined result.]

### What is fixed and what changes?
[Physical properties, geometry, loading, discretization, observations and errors.]

### Inputs, conventions and provenance
[Data paths/hashes, units, coordinate convention, parameter origin and source revision.]

### Command and output directory
[Exact command; new output path.]

### Evidence criteria
[Predeclared tolerances or diagnostic quantities; scope of any pass/fail claim.]

### Results
[Actual measurements and links. Leave explicitly pending until the run is complete.]

### Interpretation and limitations
[What the evidence supports, what remains uncertain, and plausible causes of discrepancies.]

### Resource record and next action
[Runtime, memory if measured, output size, local/Palmetto choice and reason.]

## Source material

- [Source checkpoint](https://github.com/PapaKwansa/Avant_multi_station/commit/bed2e2e439e01337cc24c8a933c0ce405c8f7928)
- [Existing verification scope and evidence gates](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/docs/verification/DECEMBER_2026_RELEASE_GATES.md)
- [Existing mechanical comparison implementation](https://github.com/PapaKwansa/Avant_multi_station/blob/bed2e2e439e01337cc24c8a933c0ce405c8f7928/src/avant_model/verification/axisymmetric_mechanics.py)

The current user instruction establishes local-first execution. The existing
verification document's December release target is not a claim that verification
or publication has been completed.

