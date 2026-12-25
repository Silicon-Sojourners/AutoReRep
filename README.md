<p align="center">
  <a href="./docs/workbench.md"><img src="./assets/homepage/autorerep.png" alt="AutoReRep method selection agent" width="242"></a>
</p>

<h3 align="center">AutoReRep</h3>

<p align="center">
  <strong>English</strong> &nbsp;·&nbsp; <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  A multi-agent system for neural representation diagnosis.
  <br>
  <strong><a href="./docs/workbench.md">Explore the V2 workbench &raquo;</a></strong>
  <br><br>
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="./docs/skill.md">Agent skill</a> &nbsp;·&nbsp; <a href="./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/">Library</a> &nbsp;·&nbsp; <a href="https://github.com/Silicon-Sojourners/AutoReRep/issues">Issues</a>
</p>

<p align="center">
  <img src="./assets/homepage/aaai.svg" alt="AAAI 2027 Main Track" height="28">
  <a href="./LICENSE"><img src="./assets/homepage/license.svg" alt="Apache 2.0 license" height="28"></a>
  <br>
  <a href="#quick-start"><img src="./assets/homepage/v2.svg" alt="Latest version V2" height="28"></a>
  <img src="./assets/homepage/agents.svg" alt="Multi-Agent Systems" height="28">
  <img src="./assets/homepage/automl.svg" alt="AutoML" height="28">
</p>

---

## From neural representation analysis to model intervention

Deep neural networks encode, organize and transform information from images, text and other signals across successive layers. Studying the internal representations that emerge helps researchers explain model behavior, diagnose failures and guide improvements.

Final predictions alone rarely tell us which blocks in a classifier are redundant, where a distribution shift first affects a network, how to repair misalignment between modalities or which parameters to update during test-time adaptation. These decisions require a closer look at how information evolves across layers, modules and time.

Researchers use tools such as UMAP, SVCCA, RSA and CKA to reduce dimensionality and compare representations. Differential geometry, algebraic topology, optimal transport, information theory and learning dynamics offer complementary perspectives on how high-dimensional representations evolve.

**How can we turn an observed pattern in a representation into reliable evidence for a specific change to the model?**

## Why is representation analysis difficult?

### Different mathematical methods answer different questions

Methods differ in their assumptions about sample correspondence, coordinate transformations, spatial structure and invariance. They also vary in how much data they require.

To compare two sets of representations with [Centered Kernel Alignment (CKA)](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/methods/M-F03-009.md), researchers must establish which samples correspond and which transformations leave the score unchanged. Even a correctly computed score can be uninformative if the method’s assumptions conflict with the data or the property under investigation.

Method selection therefore depends on the research objective, the model architecture, the relationships among samples and the intended intervention.

### Different kinds of evidence support different claims

Decodability, representational similarity, functional compatibility and the causal effects of an intervention are distinct properties.

A probe’s high accuracy may partly reflect its own capacity to fit labels. High similarity between two layers is insufficient to establish that one can safely replace the other. Conversely, layers with low static similarity may still be functionally compatible on a given task.

To justify a model change, researchers must define the question, select an appropriate method, formulate testable hypotheses, design controls and validate the proposed intervention in a separate experiment. An unchecked assumption at any stage can undermine the decision.

### Research automation leaves methodological questions open

Research agents powered by large language models can search and synthesize the literature, generate code, run experiments and refine their approach. In representation analysis, however, the criteria for deciding whether a method applies and whether the evidence is sufficient often remain implicit.

An agent can implement CKA without checking its pairing and invariance assumptions. It can also run an experiment successfully while leaving open whether the results justify the proposed change.

Two closely related questions guide our work.

**Which mathematical methods are appropriate for the model, the available data and the constraints of the task?**

**What conclusions and intervention decisions can the resulting evidence support?**

## AutoReRep

AutoReRep is a multi-agent framework for exploratory representation analysis, diagnosis of model mechanisms and evidence-guided model improvement.

Its agents iteratively select mathematical methods and evaluate the evidence, combining complementary perspectives as the research question evolves.

<p align="center">
  <a href="./assets/autorerep-method.png">
    <img src="./assets/autorerep-method.png" width="100%" alt="AutoReRep proposes explanations, selects methods, runs experiments and audits evidence before deciding whether to investigate further or test a change to the model.">
  </a>
  <br>
  <a href="./assets/autorerep-method.png"><sub>View the full method diagram</sub></a>
</p>

To build the first edition of our [structured knowledge base](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/), we screened over 4,000 papers with the help of research agents. Our team selected 252 representative papers, reviewed each one by hand and documented 150 mathematical methods.

Each record describes the problem a method addresses, its mathematical assumptions, when it applies, how to run it, the controls it requires, where it can fail and the limits of the conclusions it supports. Agents use these records to refine questions, generate hypotheses, select methods, plan experiments and design interventions. The knowledge base can grow as new research becomes available.

Given a model, data and task objective, AutoReRep translates the research question into testable hypotheses about the model’s representations. Specialized agents select complementary analyses, design experiments that distinguish competing explanations and introduce negative controls to expose spurious effects. A separate evidence auditor checks the claims against the raw experimental results.

When the evidence is insufficient, AutoReRep can narrow the question, revise a hypothesis, select another method or defer intervention. A proposed change proceeds to a separate controlled trial only when the evidence meets the criteria for that intervention.

**AutoReRep connects mathematical methods to concrete problems in deep learning so that research agents can explain why a method applies, what its results mean and whether the evidence warrants the next step.**

## Quick start

Clone the repository and run the commands below from its root.

```sh
git clone https://github.com/Silicon-Sojourners/AutoReRep.git
cd AutoReRep
```

**Try a local search.** With Python 3.11 or later, you can look up the CKA method card without starting a model service.

```sh
python -I -S AutoReRep-Skill/autorerep/scripts/kb.py search "CKA" --kind method --limit 1
```

**[Open the research workbench](./docs/workbench.md#start-locally).** On Windows, install Python 3.12 and Node.js 22.12 or later, then run [Start-AutoReRep.cmd](./Start-AutoReRep.cmd). The workbench lets you inspect hypotheses, replay decisions and review the evidence. Sandbox experiments also require Docker with a Linux engine.

**[Use the agent skill](./docs/skill.md).** To work in an existing project with Codex or Claude Code, choose the matching command and replace the path with your project directory. The installer requires Python 3.11 or later.

```sh
python AutoReRep-Skill/install.py codex --project "/path/to/project"
python AutoReRep-Skill/install.py claude --project "/path/to/project"
```

---

Questions, ideas and first-time contributions are welcome. [Open an issue](https://github.com/Silicon-Sojourners/AutoReRep/issues/new) or [submit a pull request](https://github.com/Silicon-Sojourners/AutoReRep/compare).
