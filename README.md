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

## The camera changed. Should the model change too?

Imagine a wildlife team switches to a new camera. A classifier starts confusing two bird species it used to distinguish reliably. The team can measure the drop in accuracy, but the number leaves a practical question unanswered. **Should they change how they process the images, adapt an early layer or retrain the final classifier?**

To investigate, researchers can trace how each layer represents the same scene captured by different cameras. These internal representations also offer clues about which blocks might be redundant or where a vision–language model loses the connection between an image and its caption.

Now suppose a small classifier, called a *probe*, can identify the camera from an early layer. If most photos from the new camera show a lake, the probe may simply recognize water. Even a genuine camera signal could be irrelevant to bird recognition. **Which of the differences we can measure actually affect the model’s decisions?**

## What can the evidence tell us?

A research agent can find a paper and run its code. It still needs to ask whether the method fits the available data and what the result would justify changing.

Consider [Centered Kernel Alignment (CKA)](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/methods/M-F03-009.md). Comparing features across cameras requires paired observations, such as two views of the same scene. Matching photos by species alone can pair completely different scenes. The metric also ignores some changes by design. Rotating the feature axes leaves linear CKA unchanged.

Even a high similarity score across cameras can hide a change on the few images the model gets wrong. A low score can coexist with perfectly consistent predictions. Neither score tells us whether adapting that layer will help.

## How AutoReRep chooses the next experiment

AutoReRep first checks which parts of the model researchers can observe and how the samples relate to one another. Its agents derive testable predictions from competing explanations and consult a [method library](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/) to select complementary analyses.

For the first edition, our team screened over 4,000 papers with help from research agents and reviewed 252 selected papers by hand. We documented 150 mathematical methods. Each record explains the question a method answers, its assumptions, how to run it, the controls it needs, where it can fail and which conclusions it supports.

<p align="center">
  <a href="./assets/autorerep-method.png">
    <img src="./assets/autorerep-method.png" width="100%" alt="AutoReRep proposes explanations, selects methods, runs experiments and audits evidence before deciding whether to investigate further or test a change to the model.">
  </a>
  <br>
  <a href="./assets/autorerep-method.png"><sub>View the full method diagram</sub></a>
</p>

In our example, the new camera might render colors differently, or the new photos might simply include more lakeside scenes. Without paired captures, the team can start by asking **whether changing color alone reproduces the same confusion between species**. They can vary the colors of each image while keeping the scene fixed, compare predictions on the originals and copies, and deliberately shuffle the pairs as a negative control for the similarity analysis.

A separate agent checks the raw results against the predictions and controls. Reproducing the errors would establish sensitivity to that color shift. Linking it to failures in the field still requires evidence that the new camera produces such a shift.

Once the evidence warrants a separate trial, AutoReRep can test a proposed color correction against a matched control on held-out images. Does it reduce confusion between the species while preserving performance on the original camera? When the evidence is insufficient, AutoReRep can narrow the question, try another method or recommend leaving the model unchanged.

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

---

Questions, ideas and first-time contributions are welcome. [Open an issue](https://github.com/Silicon-Sojourners/AutoReRep/issues/new) or [submit a pull request](https://github.com/Silicon-Sojourners/AutoReRep/compare).
