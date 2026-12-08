# BASS索引 · 1208

[九通道、评价定义、Raw/Norm顺序与Patch接口](../project2_deeptrace/bass/README.md)。

最终生产基线为BASS Production V1.0固定九通道与V1.1标准化交接；V2–V5保留“比较候选、空间互补、融合和失败诊断”的研究依据，但不把淘汰候选或多个旧实现混入默认代码。实验性F1_min/F8_mean不进入当前九通道默认库。

本轮适配替换路径、资源选择和输入Manifest，不改变RGB/SSIM/DCT/Wavelet公式、DF2连续输出语义、ROI定义、Raw融合顺序、Train-only Norm、共同几何和可用性掩码。公开数据可重新设置Split/拟合统计量，但应形成新版本及配置SHA。
