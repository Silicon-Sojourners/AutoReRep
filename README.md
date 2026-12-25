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

<h3 align="center">Inside the workbench</h3>

<p align="center">
  <a href="./assets/posters/01-workspace-en.png" title="Workspace · View in 4K"><img width="47%" alt="Research workspace with study objectives and filtered project results" src="./assets/posters/previews/01-workspace-en.png"></a>&nbsp;
  <a href="./assets/posters/02-knowledge-en.png" title="Research atlas · View in 4K"><img width="47%" alt="Research atlas linking questions, mathematical methods and source records" src="./assets/posters/previews/02-knowledge-en.png"></a>
  <br>
  <a href="./assets/posters/03-hypotheses-en.png" title="Hypotheses · View in 4K"><img width="31%" alt="Two competing explanations for a change in MetaCLIP accuracy" src="./assets/posters/previews/03-hypotheses-en.png"></a>&nbsp;
  <a href="./assets/posters/04-evidence-hub-en.png" title="Evidence Hub · View in 4K"><img width="31%" alt="Evidence Hub linking MetaCLIP observations to diagnostic tests before independent holdout validation" src="./assets/posters/previews/04-evidence-hub-en.png"></a>&nbsp;
  <a href="./assets/posters/05-visual-lab-en.png" title="Visual Lab · View in 4K"><img width="31%" alt="Visual Lab comparing a candidate with the baseline and controls on diagnostic data" src="./assets/posters/previews/05-visual-lab-en.png"></a>
  <br>
  <sub>Click for 4K &nbsp;·&nbsp; <a href="./assets/posters/evidence-hub-bilingual.png">Bilingual Evidence Hub poster</a></sub>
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

**To explore the library**, follow step 1 and try the local search. **To run the workbench**, continue through step 2. Autonomous studies also need a model API key and a local sandbox (steps 3–4).

### 1. Prepare your environment

Install Git, **Python 3.12** and **Node.js 22.12 or later** with npm. The first launch downloads dependencies. Run the following commands in a terminal, then keep the repository root as your working directory.

```sh
git clone https://github.com/Silicon-Sojourners/AutoReRep.git
cd AutoReRep
```

**Optional offline check.** With just Python 3.11 or later, you can look up the CKA method card. This command uses the bundled library and needs no API key, Node.js or Docker. On Windows, use `py -3.12` in place of `python` if needed.

```sh
python -I -S AutoReRep-Skill/autorerep/scripts/kb.py search "CKA" --kind method --limit 1
```

Look for `M-F03-009` in the result.

### 2. Start the workbench

**Windows (PowerShell).** Check that the Python launcher and Node.js are available, then run [Start-AutoReRep.cmd](./Start-AutoReRep.cmd). You can also double-click the file.

```powershell
py -3.12 --version
node --version
npm.cmd --version
.\Start-AutoReRep.cmd
```

The launcher creates `.venv`, installs the Python dependencies, builds the web interface and opens your browser. Use the same launcher on subsequent runs. If the `py` launcher cannot find Python 3.12 but `python --version` shows 3.12, run `python -m venv .venv` first. The launcher will reuse that environment.

**macOS or Linux (Bash/Zsh).** Create a virtual environment and build the interface once.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
npm --prefix web ci
npm --prefix web run build
python -m autorerep --open
```

For subsequent runs, activate the environment with `source .venv/bin/activate` and run `python -m autorerep --open`.

**Check the service.** Open [http://127.0.0.1:4396/](http://127.0.0.1:4396/) if the browser does not open automatically. The [status endpoint](http://127.0.0.1:4396/api/status) should show the application version and library statistics. Keep the terminal open while you work. Press `Ctrl+C` there to stop the service.

### 3. Configure your API key

Create a key with [DeepSeek](https://platform.deepseek.com/api_keys) or [OpenAI](https://platform.openai.com/api-keys). Use a model ID available to that account.

1. Open **Settings → Model & data** in the left sidebar. Under **Planning**, select **Online only**.
2. In **Model ID**, select or enter a DeepSeek (`deepseek-…`) or OpenAI (`gpt-…`) model. A fresh installation defaults to `deepseek-flash`. Check that the provider name beside **API Key** matches your key.
3. Paste the key and click **Test connection**. This checks authentication and whether the provider lists the selected model. If the model is missing, select an ID your account can access.
4. Click **Save**. A key entered here lasts only until the local service stops.

**To reuse a key after restarting**, set the matching environment variable before launch or create a plain-text `.env` file in the workbench directory. The default location is `%USERPROFILE%\.autorerep-studio\.env` on Windows and `~/.autorerep-studio/.env` on macOS/Linux. If you set `AUTOREREP_HOME`, put the file in that directory.

Keep only the line for your provider and replace the placeholder with your key.

```dotenv
DEEPSEEK_API_KEY=your_deepseek_key
OPENAI_API_KEY=your_openai_key
```

Restart the service, leave the **API Key** field blank and test the connection again. Environment variables take precedence over the file. Keep keys out of the repository, uploaded materials, screenshots and issue reports.

### 4. Run a sandbox experiment

Browsing the workbench does not require Docker. For autonomous experiments, start a **local Docker engine using Linux containers**. In a second terminal at the repository root, build the images you need in order. For CPU numerical experiments, stop after `setup_openlab`. Add `setup_torch` for PyTorch and `setup_projects` for repository projects. The initial builds need network access. The PyTorch image uses CUDA wheels, so check platform compatibility before building it on ARM hardware.

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\python.exe -m tools.setup_openlab
.\.venv\Scripts\python.exe -m tools.setup_torch
.\.venv\Scripts\python.exe -m tools.setup_projects
```

**macOS or Linux**

```sh
source .venv/bin/activate
python -m tools.setup_openlab
python -m tools.setup_torch
python -m tools.setup_projects
```

Open [New study](http://127.0.0.1:4396/#new/open), add your materials, describe your research question and select **Discuss**. Choose **Confirm goal & set limits**, review the compute budget and launch the study. Discussion sends your message, material summaries and relevant excerpts to the model provider. See the [workbench guide](./docs/workbench.md#bring-your-own-project) for input formats and study options.

### Use the skill in an existing project

You can also use [AutoReRep Skill](./docs/skill.md) in Codex or Claude Code without starting the workbench. With Python 3.11 or later, run **one** of the following commands from this repository, replacing the path with an existing project directory.

```sh
python AutoReRep-Skill/install.py codex --project "/path/to/project"
python AutoReRep-Skill/install.py claude --project "/path/to/project"
```

## Contributing

We welcome everyone interested in neural representation analysis to help build AutoReRep. You can share a research question, improve a method card, contribute a reproducible example or help make the workbench easier to use.

Questions, ideas and first-time contributions are welcome. [Open an issue](https://github.com/Silicon-Sojourners/AutoReRep/issues/new) or [submit a pull request](https://github.com/Silicon-Sojourners/AutoReRep/compare).
