<p align="center">
  <a href="#how-autorerep-works"><img src="./assets/homepage/autorerep.png" alt="AutoReRep method routing agent" width="242"></a>
</p>

<h3 align="center">AutoReRep</h3>

<p align="center">
  An AI agent for neural representation diagnosis.
  <br>
  <strong><a href="#how-autorerep-works">Explore how AutoReRep works &raquo;</a></strong>
  <br><br>
  <a href="#paper">Paper</a> &nbsp;&middot;&nbsp; <a href="./assets/autorerep-method.png">Diagram</a> &nbsp;&middot;&nbsp; <a href="#project-release">Code &amp; examples</a> &nbsp;&middot;&nbsp; <a href="https://github.com/Silicon-Sojourners/AutoReRep/issues">Issues</a>
</p>

<p align="center">
  <a href="#paper"><img src="./assets/homepage/aaai.svg" alt="AAAI 2027 Main Track" height="28"></a>
  <a href="./LICENSE"><img src="./assets/homepage/license.svg" alt="License: Apache 2.0" height="28"></a>
  <br>
  <a href="#method-library"><img src="./assets/homepage/papers.svg" alt="252 papers" height="28"></a>
  <a href="#method-library"><img src="./assets/homepage/methods.svg" alt="150 methods" height="28"></a>
  <a href="#method-library"><img src="./assets/homepage/domains.svg" alt="7 domains" height="28"></a>
</p>

---

<p align="center">
  <a href="./assets/autorerep-method.png">
    <img src="./assets/autorerep-method.png" width="100%" alt="AutoReRep turns a research question into competing hypotheses, selects and runs mathematical tests, audits the evidence, and decides whether to investigate further or validate a targeted intervention.">
  </a>
  <br>
  <a href="./assets/autorerep-method.png"><sub>View the full method diagram</sub></a>
</p>

## Two layers look alike. Can you skip one?

Imagine plotting the similarity between layers of a neural network. Two neighboring blocks stand out. Their representations look almost identical across your dataset. Skipping one block could save computation. How would you decide whether to try it?

**AutoReRep is a research agent that helps you choose mathematical methods to investigate what a neural network has learned.** Start with a question, a model, code, and data. It works through possible explanations, designs tests that can distinguish them, and tracks which conclusions the evidence supports.

In the layer example, a small difference between representations could carry the very information the model needs to tell two classes apart. That possibility changes what you might want to measure next.

| Research question | What to investigate |
| --- | --- |
| **Do the layers look alike?** | Compare their representations on the same inputs and check whether the pattern holds across subsets. |
| **Does the difference matter?** | Test whether the features that change between layers affect predictions on difficult examples. |
| **Can we skip the block?** | Evaluate a targeted change on held-out data against a matched control, with explicit criteria for what must be preserved. |

## How AutoReRep works

### Start with competing explanations

AutoReRep maps the research question to the parts of the model you can observe and the comparisons you can make with your data. It then spells out what each explanation predicts. In our example, the block might repeat earlier computation, or it might refine a decision boundary for a small group of inputs. An informative test should help distinguish these possibilities.

### Choose a method that fits the question

AutoReRep checks the assumptions behind each candidate method before selecting a specialist method, a baseline, and a complementary check. When a prerequisite is uncertain, a small pilot can help decide whether to proceed.

### Follow the evidence

Before running a test, AutoReRep records the predictions, data split, metrics, controls, and stopping rules. A separate evidence auditor checks the raw outputs against that plan and the sources behind the methods.

**A well-run test can rule out an explanation.** A failed control run leaves a different problem to solve. AutoReRep uses that distinction to decide whether to revise a hypothesis, repair the experiment, or pursue another line of inquiry.

The research record brings together the hypotheses, the evidence for and against them, and the limits of each conclusion. If the evidence warrants a change to the model, AutoReRep tests it in a separate trial. The investigation can also end with a useful diagnosis and an open question about what to change.

## Method library

The library connects 252 papers to 150 mathematical methods across seven domains. Each record describes the inputs a method needs, which controls to run, and how far the result can support a claim.

## Paper

**AutoReRep: Routing Mathematical Methods for Neural Representation Diagnosis**<br>
AAAI 2027 · Main Track

Yunhao Peng, Xulong Huo, Rui Cao, Youcheng Zhang, Dong Liu, Qiyao Hu, Xiang Zhang, Kang Li, and Zheng Wang

## Project release

We will organize and upload the [source code](./src/) and [example projects](./examples/) here after the paper is published.
