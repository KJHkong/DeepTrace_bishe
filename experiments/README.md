# 个人公开研究实验规划 · 1208

不迁移公司历史Run或训练Head。全部个人实验使用新Run ID和公开-only来源组，Train拟合Norm、Val选Checkpoint、独立Test评估。

1. 单Generator一张与单通道CPUSmoke，核验真实权重/裁剪/回贴/几何。
2. 固定数据/特征/预算，S1 RGB Raw、S2 RGB Norm、S3A前景加权、S3B分区、S4 SSIM Norm、S5 DF2 Raw。
3. M1五根与M2九通道，权重预算归一；共同通道对照，缺失性/零响应/Train均值/Identity与Natural Control报告。
4. 独立像素GT与未知Generator/跨Dataset；D4无真值仍N/A。
5. 后续CLIP与DINOv3表示对照、对齐/融合、部分解冻和分类定位联合任务。这些是计划，不是本轮实现。

配置示例位于`project2_deeptrace/detector/configs/`；修改参数另存新配置，不以示例配置或合成测试生成正式性能表。
