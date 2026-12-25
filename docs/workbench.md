# AutoReRep V2 · Research workbench preview

This local workbench implements the research procedure described in *AutoReRep: Routing Mathematical Methods for Neural Representation Diagnosis*. V2 adds project-level execution, replay and evidence inspection. Results depend on the supplied protocol, model, resources and independent evaluation.

For research inside Codex or Claude Code without launching the workbench, see [AutoReRep-Skill](skill.md).

Start at [New study](http://127.0.0.1:4396/#new/open) to bring your own materials. For a prepared project, [start from the terminal](#run-a-prepared-project) and open the same study on the [project shelf](http://127.0.0.1:4396/#workspace). Both paths use the same workbench, research agent and evidence record.

Give the agent a population, an outcome, a target magnitude and a constraint. A useful goal is “Reduce eight-day temperature MAE by 5% on unseen geographic cells without increasing error at the hottest point.” Leave the mechanism, layer and algorithm open.

## Research decisions in V2

Open **Research decisions** from the project or Evidence Hub. Scrub through the observations, paired predictions, measurement, independent analysis and subsequent action. The same read-only projection is available at `GET /api/runs/{id}/research?step={n}`. Omit the step for the latest view. A historical journal without checkpoints has no reconstructed past. Use the run, task version, record type and local ID together to resolve a citation.

The existing LangGraph driver schedules the researcher, separate design and analysis calls, sandbox measurements and an independent scorer. For a Q comparison the designer supplies competing predictions, a margin, both arms and code before seeing the result. Only fit inputs are mounted. The host checks alignment and recomputes accuracy, absolute error or squared error from raw outputs. A custom arm provides its own scalar readout. Its numeric agreement alone cannot identify the mechanism. Deleting a group measures sensitivity on observed groups. It does not generate an independent sample.

When registered study designs are exhausted, a separate selection context uses the goal, fit scorecard and target availability. It may submit one previously measured candidate or abstain. A study closed without a selection may revisit this choice once with a reason if the target is still unused. A partially exposed target pauses for inspection. Complete stored prediction pairs can be scored without repeating inference. A published score, a verified functional effect and a validated intervention have separate meanings.

Cross-project leads are private drafts. A local prediction is required before borrowing an idea. The receiving study must verify its own assumptions. Isolated studies neither supply nor consume these leads. The optional long-form research brief can fail its editorial checks without undoing the underlying measurements. Inspect the original receipts in that case.

### Reproduce the engineering checks

Run from the repository root. Substitute the local journal and knowledge directories. The replay command reads existing training receipts and predictions without opening target arrays, executing project code or making model calls.

```powershell
python -m tools.replay_inquiry "$HOME/.autorerep-studio/runs"
python -m tools.benchmark_kb "AutoReRep-Skill/autorerep/knowledge/AutoReRep-252" --method-transfer
python -m pytest tests/test_research_kernel.py tests/test_replay_inquiry.py tests/test_site_intervention.py
```

## Evidence Hub and the next experiment

The workbench uses the same project, sandbox and researcher throughout. Start at the project’s Evidence Hub. Select a J node to inspect the measurement, its scope, uncertainty, competing explanation and the actual next action. Click a method citation to inspect its source and K records. A citation is not a passed premise. The results page and the downloaded report preserve the distinction between a model explanation and the host’s measured result.

1. Ground the question in the original project, observed tensors, executable paths and grouping. H nodes may compete or share parents. Revisions leave earlier hypotheses intact.
2. Read a unit and its linked method before citing it. Route distinct specialist, baseline and confirmation methods with matched nulls. Fit, cost and diagnostics are compared within a role. For an uncertain premise, register bounds before running the fit command. Print one finite scalar on the last line or a single JSON field `{"statistic": 0.23}`. A retry keeps the original bounds. Unsupported proposals can still be explored with an explicit limitation.
3. For registered prediction projects, freeze each program, its supporting files, prediction and context before measuring it. The host compares the paired outputs on the original fit groups, checks the protected metric and records conflicts. The researcher may revise, revisit another hypothesis, add a control, seek confirmation, continue, abstain or submit a measured program. A submission locks the exact program and forecast. Only the host scores it on the target. A closed study without a selection has no target result.
4. A reported score is descriptive at most. Formal functional evidence requires the original independent diagnostic assay with measured site, aligned controls and distinct roles. An intervention needs an eligible, non-conflicting functional parent at that site, an available intervention panel and the original independent target test. Training contrasts and retrospective GPU replays confer no extra evidence level. Where a benchmark specifies multiple seeds, the replication panel governs the conclusion.

An observation archive defaults to its registered fit and target splits. If the source protocol actually supplies all four disjoint group roles, declare `"panel_contract": "original-four-way"` in the project descriptor and provide the original `data.npz` with `X`, `y`, `groups` and `role`. The fit and target arrays and their order must match the registered files. The importer verifies the metric and original roles before using the existing P/E/T path. Extra files alone do not change the experimental contract. Never split an existing evaluation to manufacture independent evidence.

The archive stores `hub/decisions.json`, hypotheses, evidence, routes and premise checks, plus a frozen target protocol when applicable. Each `fit/D*/` directory contains the exact measured program. Historical runs remain readable without reconstructed decisions.

### Registered studies

Select an existing model and input contract in **New study**. Check its fit and evaluation populations, edit the objective and set the local resource budget. The service queues the run through `POST /api/projects/{project_id}/start`. Use that same service for resumption and implementation review. The standalone `tools.run_repository` command is for ordinary prepared projects. It cannot start, continue or rewrite registered studies outside the shared queue.

The agent can inspect the original baseline, probe fit inputs, consult research units, write its own candidate programs and correct failures. It selects a measured program before the host evaluates the registered target. **Process replay** reads the journal and leaves the original selection, predictions and review intact. The graph connects each hypothesis to its observations and cited work. Check the frozen source to see which parts of the design the agent actually executed. Frozen features or predictions support downstream comparisons only. A recorded score alone does not establish a change in the original backbone.

## Start locally

On Windows, `Start-AutoReRep.cmd` prepares the Python environment, builds the interface and starts the local service. For a manual setup use the commands below. On Unix-like systems use `npm` for `npm.cmd`. The three Docker image builds can be omitted for browsing and offline work.

Use an activated Python 3.12 environment and Node.js 22.12 or later. Docker with a Linux engine is needed for sandbox experiments. Run these commands from the application checkout. Build the images once and rebuild the project image if it predates the Transformers dependencies.

```powershell
python -m pip install -e ".[taskdata,test,browser]"
python -m tools.setup_openlab
python -m tools.setup_torch
python -m tools.setup_projects
npm.cmd --prefix web ci
npm.cmd --prefix web run build
python -m autorerep --port 4396
```

Set the provider in local settings. The default is `deepseek-flash`. For CLI studies, set `DEEPSEEK_API_KEY` in the environment or in `$HOME\.autorerep-studio\.env`. A key typed into the running server belongs to that process. The workspace defaults to `$HOME\.autorerep-studio` and can be changed with `AUTOREREP_HOME`. The [paper library](../AutoReRep-Skill/autorerep/knowledge/AutoReRep-252) is selected on a fresh installation. An existing workspace keeps its saved selection.

Image construction, asset downloads and model calls use the network. Experiment commands execute inside an offline guest. The remote model receives selected source excerpts, tool output, library records and research context. Remove sensitive data and credentials from the project and logs. Keep test inputs, labels, derived features and private manifests outside the source tree.

## Bring your own project

Check the [source protocol and partitions](source-coverage.md) before uploading.

1. Upload the source ZIP, a numeric NPZ dataset and a separate checkpoint. Include the actual model definition, preprocessing, configuration and any local files needed for inference. Install missing dependencies in the image before starting. Preserve any required upstream notices.
2. Verify the inferred shapes, task, group counts and primary metric. Select the intended metric explicitly for restoration or forecasting. Check what a row represents and whether the original training data could include the target.
3. Choose the scope. **Analyze** measures hypotheses. **Optimize** also tests proposed interventions on diagnostic groups. **Intervene** additionally authorizes one final evaluation of a qualifying candidate. Select local compute, CPU, memory, GPU, command timeout, total time and diagnostic panel count.
4. Open the study overview. For a pretrained project, check the original checkpoint measurement on fit data before interpreting model observations. Use Evidence Hub to follow competing explanations and the sandbox to inspect code and command output.

### Partition the data

For explicit partitions, supply `X` and `y` with the same first dimension, plus one-dimensional `role` and `groups` arrays of that length. Use numeric finite tensors, strings for roles and integers or strings for group identifiers. Store no Python objects. The workbench also accepts built-in datasets and simple matrices. Automatic row IDs assume independent examples.

| Role | Purpose | Access |
|---|---|---|
| `fit` | Fit parameters, observe the model and rehearse programs | Labeled during exploration. Rehearsal withholds a fixed subset of whole groups. |
| `pilot` | Check execution, shape and sensitivity to query order | Visible for technical checks. Never train on these rows. |
| `diagnosis` | Test hypotheses and performance on disjoint panels | The guest receives query inputs. The host retains labels. |
| `target` | Test one frozen candidate on the final holdout | Sealed until an eligible intervention enters final evaluation. |

Assign related crops, repeated subjects or overlapping windows to the same group **before** splitting. Each group must belong to exactly one role. More rows from the same subject cannot compensate for too few independent subjects. For optimization and intervention, the first half of available panels, rounded up, tests hypotheses. The remainder tests performance. One panel leaves no independent performance test. Actual panel availability depends on group counts and previous use.

### Connect an independently runnable pretrained baseline

Place `pretrained.py` at the ZIP root. Upload a separate `.pt`, `.pth`, `.ckpt`, `.bin` or `.safetensors` checkpoint. The workbench mounts it read-only under `/weights/` with its original filename. The material summary should show that path. Uploading a model without this entry point gives the agent a file to inspect but does not establish an independent reference.

Implement two functions in the project.

| Function | Contract |
|---|---|
| `load_model(device)` | Instantiate the author architecture, load the complete published state with `load_state_dict(..., strict=True)`, move to the requested device and select evaluation mode. Use a local loader such as `torch.load(..., weights_only=True)` or Safetensors. |
| `predict(model, X)` | Apply the original preprocessing, inference and output conversion to a NumPy batch. Return finite predictions in query order. Keep each result independent of other query rows. |

The host runs the untouched source on fit inputs, measures the scores and records `baseline.json` with the device, allocation, parameter count and executed files. A checkpoint receipt records a successful state load. It cannot establish model provenance or prove that every experimental arm actually used the parameters. Inspect the source path and preserve the original weight URL, revision and license.

## Run a prepared project

To use a local prepared project, put the original inputs in the workspace under `pretrained-assets/<project-id>/`. The registration utility copies the source, weights, data and provenance to `projects/<project-id>/` and refuses to replace an existing project. Its flag is required because this path reuses an existing protocol. Use **New study** to inspect and configure a new project.

For a custom prepared project, mirror that directory layout with `source/pretrained.py`, `weights/`, `data.npz`, `provenance.json` and `metadata.json`. Include `title`, `dataset`, `metric`, `goal`, `data_note` and `weight_url` in metadata. Record the upstream repository and commit. Keep identical assessment data under one project to prevent accidental reuse.

Register only a protocol you have verified. The second command starts a model session and spends compute. Check `--help` for the resource options first.

```powershell
$project = Read-Host "Project ID"
python -m tools.register_pretrained $project --reproduce-historical
python -m tools.run_repository $project --workbench
```

## From observation to intervention

```mermaid
flowchart TD
  G[Grounding on fit] --> O[Measurements at named sites]
  O --> H[Competing hypotheses]
  H --> R[Research units and method roles]
  R --> K[Check an uncertain premise on fit]
  K --> R
  R --> A[Rehearse on fit groups]
  A -->|Design defect| R
  A -->|Submit separately| P[Formal hypothesis panel P]
  P --> B[Evidence Hub and independent review]
  B -->|Revise or branch| H
  B -->|Supported functional mechanism| D[Bounded intervention]
  D --> I[Rehearse all four arms]
  I --> E[Separate performance panel E]
  E -->|Revise| B
  E -->|Eligible and authorized| T[One frozen holdout T1]
  T --> V[Final record in Evidence Hub]
```

### Establish the mechanism

Grounding records the architecture, actual data path, observations, modifiable sites and comparison conditions. Every observation should point to a successful command that measured the stated quantity. The agent may write instruments, change the working copy, run shell commands and compare or restore checkpoints. Restoring code leaves prior evidence intact.

For each hypothesis, identify the observation it explains, the closest rival and a result that would distinguish them. Search for both the mechanism and its failure conditions. Read the actual unit and method sections. Map each mathematical operation to a tensor, axis, fitted quantity and measurable prediction. A boundary example can suggest a rival. A source match alone provides no evidence on this project.

The router selects a **specialist** to isolate the mechanism, an **interpretable baseline** to test an alternative and a **confirmation** with a different failure mode. This hypothesis baseline has a different role from the untouched model used in performance trials. Test uncertain prerequisites on fit. A passed prerequisite establishes applicability only. If an operator recurs, examine what changed in the design. Repeated structural failures can send the design back to the router without changing the evidence.

### Check the mathematics on fit

Define the estimand, sign, units, independent group and failure condition before running the program. Record a floor for each method, the required specialist advantage and a positive tolerance shared by all paired null comparisons. The controls must use comparable units.

A useful null compares two distinct operations on the same example. Name what each operation changes and which nuisance factors remain matched. The signed difference should plausibly average to zero under the null while varying across examples. An identity such as averaging a vector before and after permuting it only tests the implementation. Inspect both the mean and mean absolute difference to detect cancellation.

The agent calls `test_hypothesis(rehearsal=true)` or `evaluate(rehearsal=true)` to run the real program on a fixed group split **inside fit**. It checks pairing after reversing the query and, for four or more rows, deleting one row. Inspect the reported ranges, margins, duplicate arms and signal direction. These are descriptive checks. They produce no interval, independent evidence or panel consumption. Correct the estimator or revisit the hypothesis. Preserve the original criteria after seeing a rehearsal.

### Read a formal result

Evidence Hub presents three independent questions. **Performance** reports the paired advantage of a supervised specialist over the registered scientific rival. **Attribution** depends on the formal P protocol. **Intervention** refers to a separate original-checkpoint comparison and independent target review. A route note describes the investigator's plans and never changes these decisions.

For P, the host stores an interval for the margin over the required gain. Adding that requirement back to both endpoints recovers the interval for the signed advantage. A positive estimate with a lower endpoint above zero is a supported signal. If the interval overlaps zero the interface retains the positive trend and the uncertainty. An entirely adverse interval is a decline. A failed negative control calls for repair of attribution. Failed programs, missing measurements and label-free instruments never create performance support. The project badge lists qualifying panels across the study, without pooling different scientific questions.

Before registering, inspect `control_review` and `task_preview` in the fit rehearsal. A contrast that removes useful information on only one side should usually be a directional comparison. For a nuisance control, explain why two distinct operations should agree on average even when the scientific hypothesis is true. A mismatch returns the design for reconsideration once per route. The investigator can repair the implementation, design a new pair, retest with justification or branch to a revised hypothesis linked to earlier evidence. No model review can override the numeric audit.

A separate submission with `rehearsal=false` runs the pilot checks before registering a panel. Each guest program reads `/data/fit.npz` with labels and `/data/query.npz` with unlabeled inputs. It writes `/work/predictions.npz`. Fit all learned transforms using the fit data mounted for that invocation. After registration, a failed or interrupted query can consume its panel.

| Submission | Required arrays |
|---|---|
| Hypothesis P, `measured` | Per-example vectors `specialist`, `baseline`, `confirmation`, `control`. Use one signed control column per null. |
| Hypothesis P, supervised | Raw predictions for those four keys plus `control_reference`. For multiple controls, stack both control arrays along axis 1. The host computes `neg_mse`, `neg_mae`, `neg_log_loss`, `accuracy` (fraction), `psnr` (per image in dB) or `miou`. |
| Performance E and holdout T1 | Predictions for `candidate`, `baseline`, `control`, `reference` and label-free vectors `candidate_signal`, `control_signal` using the same measurement. |

Higher hypothesis scores favor the claim. For a mean absolute error ceiling of 2 °C, the corresponding `neg_mae` floor is −2 °C. Each supervised null is the score of the control minus the score of its paired reference. Inspect the adjusted intervals for all three floors, the specialist advantage and both sides of each control bound. Hypothesis measurements give each group equal weight and require at least ten groups for a directional finding. **U** leaves the question open. **X** marks an invalid test. Neither rejects a hypothesis. A supported functional result requires an actual manipulation at the grounded site. A descriptive association alone cannot authorize intervention.

The intervention compares the candidate with the untouched original, a competitive matched control and an independent reference. For registered pretrained models the host reruns the original predictor separately on the same blinded query and compares the submitted baseline. The host checks the three primary comparisons, a secondary safeguard, the predicted signal and an independent metric implementation. The model reviewer explains limitations and cannot change the numerical verdict.

| Primary metric | Prediction format | Secondary safeguard |
|---|---|---|
| `accuracy` | Normalized class probabilities `[N,C]` for zero-based labels | Log loss |
| `psnr` | Restored images matching the reference shape in [0,1] | SSIM |
| `mae` | Forecasts matching the target horizon | For each forecast origin and variable, take the largest ceil(H/10) observed targets, earlier timestamp first on ties, then average absolute errors at those indices. Scalar responses use RMSE. |
| `mse` | Predictions matching the target shape | MAE |
| `miou` | Foreground probabilities matching binary masks | Foreground IoU |

Only an eligible direction can advance to the single holdout. It reuses the selected diagnostic code and protocol. Read the host verdict, the paired signal interval and the secondary safeguard together. Report the actual effect size against the requested goal separately. A statistically supported improvement can still fall short of the requested magnitude. A favorable point estimate alone does not validate an intervention.

## Continue and verify

Use the original study ID. Time is checked at action boundaries, so a running measurement can finish after the deadline. For a paused study, `--minutes` adds time only when the previous allowance is exhausted. A completed study takes `--continue-goal` and adds the requested minutes with the same goal. Ordinary continuation creates no new panels. After the first eligible E result, the investigator may improve a candidate on another unused E panel. Selection keeps the strongest eligible frozen snapshot using the weakest simultaneous lower bound across its comparisons. Verification consumes T1 once.

```powershell
$study = Read-Host "Study ID"
python -m tools.run_repository $study --resume --minutes 30
```

When resuming after an E measurement, the agent receives the remaining P and E counts separately. An eligible functional P can still justify a revised intervention when P is exhausted. The first planning turn on an explicit continuation with an eligible parent and a free E proposes a new direction. The next turn restores all intervention tools. The agent may revise or stop without spending that panel. An advisory review compares the first successful rehearsal of a direction with the actual executable before formal use. It cannot grant or deny scientific support.

Read the original-model gain separately from the other two comparisons. A gain can exclude zero while its lower bound still falls short of the numerical goal. A matched null can pass numerically while both arms produce nearly indistinguishable outputs. Inspect raw differences and exact arm reuse under design diagnostics. A fit-only alert at less than 1% of the tolerance is a cue to test sensitivity, with no change to the audit or its thresholds.

The review payload pairs each signed guard gain with the raw comparator and candidate, the favorable direction and the point-estimate change. Read the interval and the recorded pass flag separately. For example, reducing log loss gives a positive gain. The workbench shows the recorded numbers first and retains the original model commentary in a disclosure. Re-reading a panel does not add evidence.

To check a study without continuing it, set `$study` to its ID and run only the checks below. They use existing records or the local library. The preview requires the running service, installed Chrome and an existing study with visible evidence. Pass `--port` to the preview if the service uses a different local port.

```powershell
python -m tools.check_cycle $study --output review.json
python -m tools.compare_routing --output retrieval.json
python -m tools.preview_cycle $study --output screens
```

For a registered study, use the same preview command with its run ID. For example, `python -m tools.preview_cycle $study --port 4424 --width 1920 --height 1080 --output screens`. It reads the current workbench, opens recorded playback, checks the evidence graph against the measured candidates, follows the selected candidate, and decodes the first two saved samples when available. A historical project or OpenLab notebook uses the same entry point and its own recorded views. The preview allows only GET requests to the specified local service. Use a different output folder for each study. Browser automation requires the optional `browser` dependencies and Chrome. Previewing a page does not revalidate its scientific claims.

`check_cycle` checks recorded panels and logged rehearsal aggregates without retraining or opening unused groups. `compare_routing` compares retrieval on matched queries. Better retrieval does not establish a better intervention. The local record under `runs/<study-id>/` contains the brief, working copies, checkpoints and per-panel protocols, matrices and audits. Review the code, provenance, logs and permissions before sharing any export. Technical records use English. The executive summary follows the selected English, Chinese or French display language.
