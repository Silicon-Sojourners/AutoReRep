"""Open examples describing the five actual numerical adapters.

IDs also address the corresponding mathematical method in the optional local
catalog. The examples do not claim that a paper performed these experiments.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Card:
    title: str
    operation: str
    limit: str
    assumption: str
    cost: str
    supervised: bool = False


PCA, MEANS = "M-F03-006", "M-F11-001"
MI, CKA = "M-F10-002", "M-F03-009"
NORM = "M-F02-002"
NAMES_EN = {
    PCA: "Principal Component Analysis",
    MEANS: "Class Conditional Expectation / Centroids",
    MI: "Discrete Mutual Information",
    CKA: "Linear Centered Kernel Alignment",
    NORM: "Readout Operator Norm",
}
CARDS = {
    PCA: Card(
        "主成分分析（PCA）",
        "对拟合样本中心化，取主要方差方向构成给定秩的正交投影。",
        "保留方差不保证保留判别信息，需在独立样本上验证分类表现。",
        "任务信息集中在高方差方向。",
        "svd",
    ),
    MEANS: Card(
        "类条件期望子空间",
        "估计各类条件均值，用类中心差异确定判别子空间。秩不足时用固定种子的随机正交方向补足。",
        "类均值无法概括类内结构，补足方向不代表类别信息，结论只适用于已有类别和指定读出头。",
        "类别间的均值差异足以表征任务信息。",
        "centroids",
        True,
    ),
    MI: Card(
        "离散互信息（MI）",
        "按拟合集上的八分位点离散化各通道激活，按通道与类别标签的经验互信息排序。",
        "估计受分箱与样本量影响，逐通道评分不识别冗余与协同效应。",
        "单通道非线性依赖可预测压缩后保留的信息。",
        "binning",
        True,
    ),
    CKA: Card(
        "线性中心核对齐（CKA）",
        "对齐样本顺序，计算每个通道与类别指示矩阵的线性中心核对齐，以此排序。",
        "对齐度不能证明因果依赖，零中心能量的通道没有可解释的对齐度。",
        "类别与表征的线性核结构相匹配。",
        "cross_covariance",
        True,
    ),
    NORM: Card(
        "读出算子范数",
        "按单通道到输出分数的线性映射范数排序，保留同等维度的通道。",
        "范数衡量单位扰动的放大程度，无法说明实际激活频率或类别依赖。",
        "固定线性读出头的权重可作为直接比较基准。",
        "readout",
    ),
}

STRATEGIES = {
    "subspace": (PCA, MEANS, "random_projection"),
    "channel": (MI, CKA, "random_channels"),
}

UNITS = {
    "subspace": (
        "低秩投影与分类信息保留",
        "在同一批表征上，主成分与类中心给出的子空间能否保留固定分类头的判别能力？"
        "与读出范数选取的等维通道、等秩随机投影比较，并破坏标签对应关系复核监督方法。",
    ),
    "channel": (
        "通道筛选与标签关联",
        "在固定宽度预算下，通道与标签间的互信息或线性核对齐能否指导通道筛选？"
        "比较读出范数、随机通道与置换标签后的结果，检查筛选收益是否超过对照。",
    ),
}
