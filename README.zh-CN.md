<p align="center">
  <a href="./docs/workbench.md"><img src="./assets/homepage/autorerep.png" alt="AutoReRep 方法选择智能体" width="242"></a>
</p>

<h3 align="center">AutoReRep</h3>

<p align="center">
  <a href="./README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  面向神经网络表征诊断的多智能体系统。
  <br>
  <strong><a href="./docs/workbench.md">探索 V2 研究工作台 &raquo;</a></strong>
  <br><br>
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp; <a href="./docs/skill.md">智能体技能</a> &nbsp;·&nbsp; <a href="./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/">知识库</a> &nbsp;·&nbsp; <a href="https://github.com/Silicon-Sojourners/AutoReRep/issues">问题反馈</a>
</p>

<p align="center">
  <img src="./assets/homepage/aaai.svg" alt="AAAI 2027 主会" height="28">
  <a href="./LICENSE"><img src="./assets/homepage/license.svg" alt="Apache 2.0 许可证" height="28"></a>
  <br>
  <a href="#快速开始"><img src="./assets/homepage/v2.svg" alt="最新版本 V2" height="28"></a>
  <img src="./assets/homepage/agents.svg" alt="多智能体系统" height="28">
  <img src="./assets/homepage/automl.svg" alt="AutoML" height="28">
</p>

<h3 align="center">工作台实机展示</h3>

<p align="center">
  <a href="./assets/posters/01-workspace-zh.png" title="研究工作台 · 查看 4K 原图"><img width="47%" alt="研究工作台，查看研究目标与筛选后的项目记录" src="./assets/posters/previews/01-workspace-zh.png"></a>&nbsp;
  <a href="./assets/posters/02-knowledge-zh.png" title="研究单元图谱 · 查看 4K 原图"><img width="47%" alt="研究单元图谱，查看研究问题与数学方法之间的关联" src="./assets/posters/previews/02-knowledge-zh.png"></a>
  <br>
  <a href="./assets/posters/03-hypotheses-zh.png" title="竞争假设 · 查看 4K 原图"><img width="31%" alt="竞争假设，比较 MetaCLIP 准确率变化的两种解释" src="./assets/posters/previews/03-hypotheses-zh.png"></a>&nbsp;
  <a href="./assets/posters/04-evidence-hub-zh.png" title="证据中心 · 查看 4K 原图"><img width="31%" alt="证据中心，追溯 MetaCLIP 研究的观察与诊断实验，尚未进行独立留出验证" src="./assets/posters/previews/04-evidence-hub-zh.png"></a>&nbsp;
  <a href="./assets/posters/05-visual-lab-zh.png" title="可视化实验室 · 查看 4K 原图"><img width="31%" alt="可视化实验室，在诊断集上对比候选方法、基线与对照" src="./assets/posters/previews/05-visual-lab-zh.png"></a>
  <br>
  <sub>点击查看 4K 原图 &nbsp;·&nbsp; <a href="./assets/posters/evidence-hub-bilingual.png">证据中心双语长图</a></sub>
</p>

---

## 从神经表征分析到模型干预

深度神经网络在处理图像、文本等信号时，会在不同层级形成内部表征。这些表征承载了模型对输入信息的编码、组织与变换过程。理解这一过程，是揭示模型内部机制、诊断模型缺陷以及指导模型优化的重要基础。

无论是识别分类网络中的冗余模块、定位分布偏移对模型的影响、修复多模态模型中的表征对齐问题，还是确定测试时自适应过程中应当更新的参数范围，仅凭模型的最终预测结果往往难以获得充分的判断依据。研究者需要进一步深入模型内部，分析信息在不同层、模块及时间维度上的组织与演化规律。

围绕这一目标，研究者发展了大量数学分析方法。从 UMAP、SVCCA、RSA 和 CKA 等常用的降维与表征相似性分析方法，到微分几何、代数拓扑、最优传输、信息论和学习动力学等领域的数学工具，不同方法为理解高维神经表征提供了丰富的研究视角。

然而，**如何从观测到的表征现象出发，获得足以指导模型干预的可靠证据，仍然是一项具有挑战性的问题。**

## 表征分析为何如此困难？

### 不同的数学方法回答不同的问题

不同的表征分析方法建立在不同的数学假设之上，对样本对应关系、坐标变换、空间结构、不变性以及数据规模有着各自的要求。

例如，使用[中心核对齐（CKA）](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/methods/M-F03-009.md)比较两组神经表征时，需要明确样本之间的对应关系，并考虑其对特定坐标变换的不变性。当研究目标、数据关系或模型机制与方法的数学假设不一致时，即使计算过程完全正确，所得结果也可能难以回答原本的研究问题。

因此，合理的方法选择需要综合考虑研究目标、模型结构、数据关系以及预期的干预方式。

### 不同层级的证据具有不同的推断边界

统计可解码性、表征相似性、功能兼容性与因果可干预性之间存在重要区别。

较高的探针准确率可能部分来源于探针自身对标签关系的拟合能力。两个网络层之间较高的表征相似性，也不足以证明它们可以被安全替换。反过来，静态表征相似性较低的网络层，在特定任务下仍可能具有功能兼容性。

从表征现象到模型优化，需要经过研究问题的明确、数学方法的选择、实验假设的构建、必要对照的设计以及独立的干预验证。任何一个环节中未经检验的假设，都可能使最终的优化决策失去可靠依据。

### 自动化研究仍然面临方法论挑战

近年来，基于大语言模型的科研智能体已经能够完成文献检索、知识综合、代码生成、实验执行及迭代优化等工作。然而，在神经表征研究中，方法的适用性与证据的充分性仍然缺乏系统性的约束。

一个能够检索并实现 CKA 的智能体，未必会主动检查其样本对应要求与不变性是否符合当前研究目标。一个能够成功执行实验的智能体，也未必能够判断所得证据是否足以支持特定的模型修改。

这使得自动化表征研究面临两个紧密关联的核心问题。

**在当前模型、数据和任务约束下，应当选择什么数学方法？**

**通过这些方法获得的证据，能够支持怎样的模型分析与干预决策？**

## AutoReRep

AutoReRep 是一个由数学方法知识驱动的多智能体研究框架，面向神经网络表征的探索性分析、机制诊断与模型优化。

我们将表征驱动的模型改进过程建模为一个持续的方法选择与证据验证过程，使智能体能够根据具体研究问题，在不同数学视角之间进行探索、组合与验证。

<p align="center">
  <a href="./assets/autorerep-method.png">
    <img src="./assets/autorerep-method.png" width="100%" alt="AutoReRep 从研究问题出发，提出假设、选择方法、执行实验并审查证据，再决定是继续诊断还是验证干预方案。">
  </a>
  <br>
  <a href="./assets/autorerep-method.png"><sub>查看完整方法图</sub></a>
</p>

为了赋予智能体系统性的数学方法选择能力，我们在智能体辅助下，从四千余篇论文中筛选出 252 篇代表性论文，经人工逐篇复核，构建了首版涵盖 150 种数学方法的[结构化知识库](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/)。

知识库系统地记录了每种方法所对应的问题表述、数学假设、适用条件、执行过程、必要对照、潜在失效模式以及结果所能支持的结论边界。这些知识直接参与智能体的研究问题重构、假设生成、方法选择、实验规划与干预设计，并能够随着新的研究成果持续扩展。

在具体研究过程中，AutoReRep 首先结合模型结构、数据关系与任务目标，将用户提出的研究需求转化为可检验的表征假设。随后，多个智能体协同选择具有互补性的数学分析方法，设计能够区分竞争性解释的实验与负对照，并对原始实验结果进行独立的证据审查。

当现有证据不足时，系统可以进一步缩小研究问题、修正研究假设、重新选择分析方法，或暂缓模型干预。只有当证据满足相应的干预条件时，候选优化方案才会进入独立的受控验证阶段。

**AutoReRep 希望在丰富的数学方法与具体的深度学习研究问题之间建立联系，让智能体能够理解一种方法为何适用、实验结果意味着什么，以及现有证据是否足以支持下一步行动。**

## 快速开始

**只想查方法**，完成第 1 步的本地检索即可。**想打开研究工作台**，继续完成第 2 步。运行自主研究还需要配置模型 API Key 和本地实验沙箱，见第 3、4 步。

### 1. 准备环境

工作台推荐使用 **Python 3.12** 和 **Node.js 22.12 或更高版本**（含 npm）。安装 Git 后，打开终端，克隆仓库并进入项目根目录。首次启动需要联网下载依赖。

```sh
git clone https://github.com/Silicon-Sojourners/AutoReRep.git
cd AutoReRep
```

**试一次本地检索（可选）。** 只要有 Python 3.11 或更高版本，就可以在随仓库提供的知识库中查询 CKA 方法卡，无需 API Key、Node.js 或 Docker。Windows 下如果找不到 `python`，可以换成 `py -3.12`。

```sh
python -I -S AutoReRep-Skill/autorerep/scripts/kb.py search "CKA" --kind method --limit 1
```

返回结果中应包含方法编号 `M-F03-009`。

### 2. 启动研究工作台

**Windows（PowerShell）**

先检查 Python 启动器和 Node.js 是否可用，再运行 [Start-AutoReRep.cmd](./Start-AutoReRep.cmd)。也可以在文件管理器中双击该文件。

```powershell
py -3.12 --version
node --version
npm.cmd --version
.\Start-AutoReRep.cmd
```

启动脚本会创建 `.venv` 虚拟环境、安装 Python 依赖、构建前端并打开浏览器。以后运行同一个脚本即可。如果 `py` 启动器找不到 Python 3.12，但 `python --version` 显示版本为 3.12，可以先运行 `python -m venv .venv`，启动脚本会复用该环境。

**macOS 或 Linux（Bash / Zsh）**

首次运行时，在项目根目录创建虚拟环境、安装依赖并构建前端。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
npm --prefix web ci
npm --prefix web run build
python -m autorerep --open
```

以后启动时，先运行 `source .venv/bin/activate`，再运行 `python -m autorerep --open`。

**确认启动成功。** 如果浏览器没有自动打开，请访问 [http://127.0.0.1:4396/](http://127.0.0.1:4396/)。[服务状态页](http://127.0.0.1:4396/api/status)应显示应用版本和知识库统计信息。使用期间请保持终端开启，结束时在该终端按 `Ctrl+C` 停止服务。

### 3. 配置 API Key

在 [DeepSeek](https://platform.deepseek.com/api_keys) 或 [OpenAI](https://platform.openai.com/api-keys) 平台创建 API Key，并确认该账户可用的模型 ID。

1. 点击左侧栏的 **本地设置 → 模型与数据**，在 **研究规划** 中选择 **仅在线模型**。
2. 在 **模型 ID** 中选择或输入 DeepSeek（`deepseek-…`）或 OpenAI（`gpt-…`）的模型 ID。首次安装默认使用 `deepseek-flash`。确认 **API Key** 旁显示的服务商与你的密钥一致。
3. 粘贴密钥，点击 **测试连接**。工作台会验证身份，并检查服务商返回的模型列表中是否包含所选 ID。如果提示模型不可用，请改用该账户有权访问的模型 ID。
4. 点击 **保存设置**。在界面中输入的密钥只在当前服务进程中有效，重启服务后需重新输入。

**如果希望重启后继续使用密钥**，可以在启动前设置对应的环境变量，或在工作台目录中创建纯文本文件 `.env`。Windows 默认路径为 `%USERPROFILE%\.autorerep-studio\.env`，macOS 和 Linux 默认路径为 `~/.autorerep-studio/.env`。如果设置了 `AUTOREREP_HOME`，请把文件放在该目录下。

只保留你使用的服务商对应的那一行，将占位内容替换为自己的密钥。

```dotenv
DEEPSEEK_API_KEY=your_deepseek_key
OPENAI_API_KEY=your_openai_key
```

重启服务，保持 **API Key** 输入框为空，再次测试连接。环境变量优先于文件中的配置。请勿将密钥提交到仓库，或放入上传的研究材料、截图和 Issue 中。

### 4. 运行沙箱实验

浏览工作台无需安装 Docker。运行自主实验时，请先启动使用 **Linux 容器的本地 Docker 引擎**。新开一个终端，进入项目根目录，按以下顺序构建所需镜像。只做 CPU 数值实验时，运行到 `setup_openlab` 即可。使用 PyTorch 时继续运行 `setup_torch`，运行代码仓库项目时再执行 `setup_projects`。首次构建需要联网。PyTorch 镜像使用 CUDA 版本的安装包，使用 ARM 设备时请先确认平台兼容性。

**Windows（PowerShell）**

```powershell
.\.venv\Scripts\python.exe -m tools.setup_openlab
.\.venv\Scripts\python.exe -m tools.setup_torch
.\.venv\Scripts\python.exe -m tools.setup_projects
```

**macOS 或 Linux**

```sh
source .venv/bin/activate
python -m tools.setup_openlab
python -m tools.setup_torch
python -m tools.setup_projects
```

打开[新建研究](http://127.0.0.1:4396/#new/open)，添加材料，描述研究问题，点击 **分析并讨论**。选择 **确认目标，配置资源**，核对计算预算后再启动研究。讨论时，工作台会将消息、材料摘要以及相关片段发送给模型服务商。输入格式和研究选项详见[工作台指南](./docs/workbench.md#bring-your-own-project)。

### 在现有项目中使用 Skill

也可以直接在 Codex 或 Claude Code 中使用 [AutoReRep Skill](./docs/skill.md)，无需启动工作台。使用 Python 3.11 或更高版本，在本仓库根目录选择对应的**一条命令**，将路径替换为已有项目的目录。

```sh
python AutoReRep-Skill/install.py codex --project "/path/to/project"
python AutoReRep-Skill/install.py claude --project "/path/to/project"
```

## 欢迎参与共建

我们非常欢迎所有对神经表征分析感兴趣的开发者和研究者一起共建 AutoReRep。你可以分享研究中遇到的问题、完善一张方法卡、贡献一个可复现的案例，或帮助我们改进工作台的使用体验。

无论是提问、分享想法，还是第一次参与开源项目，都欢迎你[提交 Issue](https://github.com/Silicon-Sojourners/AutoReRep/issues/new) 或[发起 Pull Request](https://github.com/Silicon-Sojourners/AutoReRep/compare)。
