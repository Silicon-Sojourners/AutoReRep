# 样本展厅组件

展厅入口为 `#run/<研究编号>/gallery`。预训练工程首页使用同一数据源显示前四行图像对。只读加载使用 GET `/api/runs/{id}/gallery`。在“结果整理 Agent”抽屉中明确点击整理才会 POST 到同一地址。历史项目缺少素材时，展厅显示原因，不用训练样本代替测试数据。

## 交付给组件的数据

以 [model.ts](model.ts) 的 Gallery 为准。一个组件对应一列，共用说明和坐标范围。每个样本的 views 根据列 id 填充，缺少的单元格标注未记录。样本有唯一 id，可选 truth、baseline、candidate 分别表示真值及两个预测。before 和 after 为相同指标上的逐样本损失，损失变化为 after − before。显示损失改善只代表这个样本的数值变化。正式结论和全部比较请查看研究结果。

| kind | 行内数据 | 渲染方式 |
| --- | --- | --- |
| image | url | 原比例图像 |
| boxes | url 与 boxes | 归一化 x、y、w、h 和可选 label。以左上角为原点，框和图使用相同视窗 |
| heatmap | url 或二维 values | 优先显示归档位图。矩阵使用分段色阶，附最低和最高值 |
| bars | 一维 values 和 labels | 横条长度对应数据量值。组件提供 domain 数组时使用共同范围。概率向量使用 [0,1]，不对截取的 Top 3 再归一化 |
| series | values 与可选 labels | 按记录顺序显示一维轨迹，二维输入的每行是一条轨迹 |
| cloud | points | XYZ 坐标，可选 RGB 颜色。放大后拖动或键盘旋转 |
| gaussian | points | 每行依次为 x、y、z、r、g、b、sigma、opacity。按深度合成各向同性的高斯投影 |

图片使用同研究目录下的 `/api/runs/<研究编号>/gallery/media/<文件名>` 或内嵌 PNG、JPEG、WebP。点集的颜色通道取值 0 到 255，sigma 和坐标使用同一单位，opacity 取值 0 到 1。高斯投影用于检查已有点样本，无法替代带完整协方差和球谐系数的三维场景重渲染。真实过程图应说明测量方式，禁止将输入像素或遮挡响应解释为内部注意力权重。

Agent 可以在原列之外选择一个以 `focus` 标识的补充视图，前端使用机器人图标标识。分类状态只由已核对的 truth_index、baseline_index、candidate_index 确定，避免同名类别导致误判。

## 添加一种展示方式

1. 在后端从已评分的同一批样本提取测量，保存原始数据来源、分区、完整数量、选择依据和新组件数据。按需预计算缩略图，避免给每行发送整个场景。
2. 在 model.ts 的 kinds 和 Asset 中声明组件类型和数据格式。在 [GalleryAsset.vue](GalleryAsset.vue) 中按 kind 绑定已导入的 Vue 组件。只解释结构化数据，模型输出不包含可执行代码。
3. 默认视图是桌面表格中的缩略图。large 为 true 时展示交互细节，并支持切换样本。基线与干预尽量使用相同的量程和坐标定义。
4. 用 [gallery60.test.ts](../../tests/gallery60.test.ts) 覆盖组件登记、缺失素材和数据源约束，运行 `npm test` 与 `npm run build`。
