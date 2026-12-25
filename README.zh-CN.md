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

先克隆仓库，进入项目根目录。

```sh
git clone https://github.com/Silicon-Sojourners/AutoReRep.git
cd AutoReRep
```

**先试一次本地检索。** 使用 Python 3.11 或更高版本即可查找上文的 CKA 方法卡，无需启动模型服务。

```sh
python -I -S AutoReRep-Skill/autorerep/scripts/kb.py search "CKA" --kind method --limit 1
```

**[启动研究工作台](./docs/workbench.md#start-locally)。** 在 Windows 上安装 Python 3.12 和 Node.js 22.12 或更高版本，然后运行 [Start-AutoReRep.cmd](./Start-AutoReRep.cmd)。你可以在工作台中查看假设、回放研究决策并核查证据。运行沙箱实验还需要使用 Linux 引擎的 Docker。

**[在现有项目中使用智能体技能](./docs/skill.md)。** 根据你使用的 Codex 或 Claude Code，选择对应的一条命令，将路径替换为现有项目的目录。安装脚本需要 Python 3.11 或更高版本。

```sh
python AutoReRep-Skill/install.py codex --project "/path/to/project"
python AutoReRep-Skill/install.py claude --project "/path/to/project"
```

---

欢迎对表征诊断感兴趣的开发者和研究者[提交 Issue](https://github.com/Silicon-Sojourners/AutoReRep/issues/new) 交流想法，或通过 [Pull Request](https://github.com/Silicon-Sojourners/AutoReRep/compare) 一起改进项目。
