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

## 两个网络层的表征很相似，能删掉其中一层吗？

深度神经网络处理图像、文本等输入时，会在各层形成内部表征。这些表征由具体的特征构成，常以特征向量或特征图的形式呈现。当模型在新数据上的表现下降时，比较不同层的表征可以帮助研究者缩小排查范围。

假设相邻两层提取的特征几乎相同，其中一层可能存在冗余。但两层之间那一点微小的差异，也可能恰好是模型区分两个易混淆类别的关键。**如果跳过这一层，模型还能分清这两个类别吗？**

AutoReRep 帮助研究者把这个问题转化为可以检验的假设。多个智能体分工协作，提出不同解释、选择数学方法、设计实验并审查证据。在这个例子中，可以让原模型和跳过该层的模型在相同条件下处理同一批留出样本，逐一比较预测结果，再检查整体分数是否掩盖了某个类别上的性能下降。

<p align="center">
  <a href="./assets/autorerep-method.png">
    <img src="./assets/autorerep-method.png" width="100%" alt="AutoReRep 从研究问题出发，提出假设、选择方法、执行实验并审查证据，再决定是继续诊断还是验证干预方案。">
  </a>
  <br>
  <a href="./assets/autorerep-method.png"><sub>查看完整方法图</sub></a>
</p>

## 为什么方法选择很重要？

以[中心核对齐（CKA）](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/methods/M-F03-009.md)为例，两组特征必须来自同一批样本，且样本顺序一一对应。打乱其中一组的顺序，就破坏了这种对应关系。旋转特征坐标轴时，线性 CKA 的分数保持不变，但只缩放其中一个坐标轴，分数就可能改变。因此，解释相似度分数之前，需要先弄清这种方法能识别哪些差异，又会忽略哪些变化。

在构建首版[方法知识库](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/)时，研究团队在智能体辅助下，从四千余篇论文中筛选出 252 篇代表性论文，经人工逐篇复核，整理出 150 种数学方法。每张方法卡都记录了方法要回答的问题、数学假设、适用条件、必要对照、可能失效的情形，以及结果所能支持的结论边界。随着新方法和新证据的加入，知识库可以持续扩充。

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

## 欢迎参与

你在自己的模型上遇到了什么难以解释的现象？欢迎[提交 Issue](https://github.com/Silicon-Sojourners/AutoReRep/issues/new)，一起讨论研究问题、反馈错误或推荐新方法。无论是补充一张方法卡、分享一个可复现的案例、增加测试，还是改进文档，都欢迎[提交 Pull Request](https://github.com/Silicon-Sojourners/AutoReRep/compare)。欢迎所有对表征诊断感兴趣的开发者和研究者加入，也期待你的第一次开源贡献。
