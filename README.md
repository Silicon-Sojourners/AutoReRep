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

## If two layers look alike, can you skip one?

As a neural network processes an image or a passage of text, each layer builds an internal representation of the input. Researchers can inspect these features as vectors or feature maps. When a model struggles with new data, comparing representations can help narrow the search for what went wrong.

Suppose two neighboring layers produce nearly identical features. One layer might be redundant. A small difference, though, could be exactly what separates two easily confused classes. **Would the model still recognize both classes if you skipped that layer?**

AutoReRep helps turn that question into a test. Its agents propose competing explanations, choose mathematical methods, design experiments and review the evidence. In this example, they can compare the original model with a version that bypasses the layer on the same held-out inputs, then check which predictions changed and whether the overall score hides a drop for either class.

<p align="center">
  <a href="./assets/autorerep-method.png">
    <img src="./assets/autorerep-method.png" width="100%" alt="AutoReRep proposes explanations, selects methods, runs experiments and audits evidence before deciding whether to investigate further or test a change to the model.">
  </a>
  <br>
  <a href="./assets/autorerep-method.png"><sub>View the full method diagram</sub></a>
</p>

## Why method choice matters

Consider [Centered Kernel Alignment (CKA)](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/methods/M-F03-009.md). The two sets of features must describe the same samples in the same order. Shuffling one set breaks the pairing. Rotating the feature axes leaves linear CKA unchanged, while rescaling just one axis can change the score. Before interpreting a similarity score, it helps to ask which differences the method can detect.

To build the first edition of the [method library](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/), our team used research agents to screen over 4,000 papers. We selected 252 representative papers, reviewed each one by hand and documented 150 mathematical methods. Each entry explains the question a method addresses, its assumptions, when it applies, which controls it needs, where it can fail and what conclusions the results support. The library can grow as contributors add methods and evidence.

## Quick start

Clone the repository and run the commands below from its root.

```sh
git clone https://github.com/Silicon-Sojourners/AutoReRep.git
cd AutoReRep
```

**Try a local search.** With Python 3.11 or later, you can look up the method from the example without starting a model service.

```sh
python -I -S AutoReRep-Skill/autorerep/scripts/kb.py search "CKA" --kind method --limit 1
```

**[Open the research workbench](./docs/workbench.md#start-locally).** On Windows, install Python 3.12 and Node.js 22.12 or later, then run [Start-AutoReRep.cmd](./Start-AutoReRep.cmd). The workbench lets you inspect hypotheses, replay decisions and review the evidence. Sandbox experiments also require Docker with a Linux engine.

**[Use the agent skill](./docs/skill.md).** To work in an existing project with Codex or Claude Code, choose the matching command and replace the path with your project directory. The installer requires Python 3.11 or later.

```sh
python AutoReRep-Skill/install.py codex --project "/path/to/project"
python AutoReRep-Skill/install.py claude --project "/path/to/project"
```

## Join the project

What would you like to investigate in your own model? [Open an issue](https://github.com/Silicon-Sojourners/AutoReRep/issues/new) to ask a question, report a bug or suggest a method. If you have a new method card, a reproducible example, a test or a clearer explanation, we welcome your [pull request](https://github.com/Silicon-Sojourners/AutoReRep/compare). Developers and researchers at all experience levels are welcome, including first-time contributors.
