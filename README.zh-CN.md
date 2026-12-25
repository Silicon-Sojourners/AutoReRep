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

## 换了相机，模型也要跟着改吗？

假设一支野生动物监测团队换了相机，原本能被模型准确区分的两种鸟，现在经常被认错。团队很快就能算出准确率下降了多少，却很难仅凭这个数字决定下一步。**接下来该调整图像预处理，微调网络的前几层，还是重新训练最后的分类器？**

研究者可以沿着网络逐层观察它提取的特征，看看新旧相机拍摄的图像从哪一层开始表现出差异。这些内部表征也能为其他问题提供线索，比如网络中哪些模块可能存在冗余，或者视觉语言模型在哪个环节没能把图像和文字对应起来。

假设研究者用网络前几层的特征训练了一个小分类器，也就是常说的“探针”。它能准确判断照片来自哪台相机。如果新相机拍到的照片大多以湖面为背景，探针可能只是学会了认湖面。即使这一层确实记录了相机成像的特点，模型在识别鸟类时也可能根本没用到这些信息。**我们测到的差异中，哪些真正影响了模型的判断？**

## 证据能支持什么结论？

智能体可以帮研究者检索论文、编写代码和运行实验。即使代码运行无误，仍有两个问题需要回答。现有数据是否满足方法的前提？实验结果能为哪些改动提供依据？

以[中心核对齐（CKA）](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/methods/M-F03-009.md)为例。用它比较新旧相机图像的表征时，两组样本需要一一配对，例如让两台相机拍摄同一场景。仅仅因为两批照片里都有同一种鸟，就把它们逐行配对，算出的分数很难解释。方法本身也决定了我们能看到哪些变化。比如，旋转特征坐标轴不会改变线性 CKA 的分数。

即使样本配对正确，新旧相机图像的表征整体上很相似，也可能恰好在模型认错的那几张照片上存在关键差异。反过来，表征的相似度很低，模型给出的预测却可能完全一致。仅凭这个分数，仍然无法判断微调这一层有没有用。

## AutoReRep 如何选择下一步实验？

AutoReRep 先检查研究者能观测到模型中的哪些信号，以及样本之间存在什么样的对应关系。多个智能体针对不同解释，分别推导出可以用实验检验的预测，再从[方法知识库](./AutoReRep-Skill/autorerep/knowledge/AutoReRep-252/)中选择可以相互补充的分析方法。

构建首版知识库时，研究团队在智能体辅助下，从四千余篇论文中筛选出 252 篇代表性论文，经人工逐篇复核，整理出 150 种数学方法。每张方法卡都记录了它能回答的问题、数学假设、适用条件、执行步骤、必要对照、可能失效的情形，以及结果所能支持的结论边界。

<p align="center">
  <a href="./assets/autorerep-method.png">
    <img src="./assets/autorerep-method.png" width="100%" alt="AutoReRep 从研究问题出发，提出假设、选择方法、执行实验并审查证据，再决定是继续诊断还是验证干预方案。">
  </a>
  <br>
  <a href="./assets/autorerep-method.png"><sub>查看完整方法图</sub></a>
</p>

回到相机的例子。两台相机的色彩响应可能不同，也可能只是新照片里湖边的场景更多。如果没有配对拍摄的照片，研究者可以先问一个更具体的问题。**只改变图像的色彩，能否让模型再次混淆这两种鸟？** 研究者可以复制同一批照片，只改变副本的色彩，保持场景不变，逐一比较原图和副本的预测结果。做表征相似性分析时，还可以故意打乱配对关系，作为负对照。

负责审查证据的智能体会根据事先写下的预测和对照条件核查原始结果。如果实验重现了同样的误判，就有证据表明模型对这种色彩变化敏感。要进一步解释野外监测中的误判，还得确认新相机确实引入了这样的色彩变化。

有了足够的依据，AutoReRep 才会在独立实验中验证色彩校正方案。它会用预先留出的图像，将校正方案与匹配的对照方案进行比较，检验两种鸟的混淆是否减少，同时确认模型在旧相机图像上的表现能否保持稳定。证据不足时，它可以缩小问题范围、改用其他方法，或建议暂时保留原模型。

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
