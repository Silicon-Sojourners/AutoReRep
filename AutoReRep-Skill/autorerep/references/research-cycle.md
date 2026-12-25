# From a research goal to a test

## Ground the problem

Trace the project's actual loader, split keys, model, checkpoint, training entry point and evaluator. Verify the loaded weights and reproduce the reference behavior on permitted data. Preserve the native configuration, training population, supervision and comparison budget. Label any smaller trial as a pilot. Record discrepancies before comparing scores.

Write a task card with the quantity to estimate, target population, allowed actions, resources, success criterion, preservation requirements and requested evidence level. Keep two maps.

- **Computation.** Trace inputs through named sites to outputs. Mark what can be observed or changed, including state carried across steps.
- **Observation.** Run a probe. Record tensor shapes, axes, units, sample keys and valid relations across observations. Equal row counts alone cannot establish pairing. Trace the observed site to a particular forward pass and checkpoint.

Log which outcomes informed each decision. **Design** informs hypotheses. **Calibration** sets designated nuisance parameters or thresholds. Reveal **HypothesisAudit** outcomes only after freezing their test. Reserve **TargetAudit** for the independent intervention trial. These are information roles. Preserve native splits and track dependence even when keys overlap. An outcome used to revise a decision becomes design history for the child. Obtain fresh evidence for that decision or use a prespecified selection-aware analysis. Keep target outcomes and derived summaries out of all design and selection.

## Explain before choosing a tool

Compare observations on matched cases. Form competing mechanisms at specific sites. For each, predict a measurable difference, identify its scope and name an outcome that would narrow or defeat it. Find a contrast on which the rivals predict different results. If both predict the same sign, test a difference in magnitude, ordering or response to a controlled change.

For example, if errors correlate with feature norm, class composition might explain both. Compare within matched classes and conditions. Preserve that composition when breaking the proposed relation. Specify in advance what residual effect would distinguish the explanations.

## Route through the knowledge base

1. Describe the module, readable and writable state, mechanism, object, valid relation and permitted action. Add the estimand, prediction, evidence target and failure condition. Search **research units first** using these concepts. Leave method names out of the initial query.
2. Check object and interface compatibility. Read promising unit cards and boundary cases. Follow actual unit → relation → method links. Capture the IDs, relation type and evidence locator. A `contrasts` link can warn of a mismatch. Verify the applicable claim in the card. Record missing coverage explicitly.
3. Map the mathematical object to measured tensors. Distinguish strict correspondence, an operational proxy within its validated scope and a heuristic analogy requiring operationalization and a functional test. Exclude unestablished links. Separate your own derivation from the cited source.
4. Mark each premise `1` satisfied, `0` violated or `*` unresolved. Cite code or observations for interfaces. For unknown numerical conditions, register the smallest diagnostic that could change eligibility. Exclude a failed method and suspend an unresolved one. A **Prerequisite** result updates eligibility only.
5. Compare eligible options on fit, input relations, attainable evidence, controls, numerical checks and cost. Remove an option only if another is demonstrably at least as good on every attribute and better on one. Preserve unknown comparisons. Break ties by method ID.

Select one distinct method per available role. The **specialist** has the closest correspondence, then highest attainable level. The **baseline** is the cheapest adequate, interpretable comparison. **Confirmation** tests the same quantity or a prior consequence under different assumptions. Specify separate tests and the specialist's required incremental value. Carry forward all controls required by the task, methods and predictions.

## Freeze the test and run it

Before exposing outcomes, write a **Prerequisite**, **Hypothesis** or **Intervention** protocol using [field notes](field-notes.md). Define mutually exclusive, exhaustive decision regions. Justify precision and support for the actual statistical unit. Preserve pairing, clustering, time order and shared state. Model seeds vary training randomness. Repeated tokens, windows or seeds cannot stand in for independent subjects. Account jointly for sibling tests, selection and interim looks.

Trace every derived operation to executable code. Check sign, axis, normalization, step size and domain. For a differentiable readout `f` and proposed direction `d`, compare `grad(f) · d` with `[f(z + h d) − f(z − h d)] / (2h)` at multiple small feasible steps. Hold inputs and randomness fixed. Check the zero step against the unmodified path. A local match alone cannot predict finite-step gain. Test whether a proxy preserves the relevant ordering across permitted conditions. If code diverges from the derivation, retain the discrepancy and correct it in a versioned run.

Run the frozen comparison. Save raw keyed outputs, controls, failures, commands, changes and resource use. Send the artifacts to the [Evidence Decision Hub](evidence-hub.md).
