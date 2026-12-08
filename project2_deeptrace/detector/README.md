# DeepTrace · Detector 与 Localization

日期：2026-12-08。定位头、Loss、缓存训练和分类/空间指标源码已按授权迁移；未打包公司分类器/权重或业务数据。真实公开CLIP与单卡5090仍需验收。

## 模型整体架构

```mermaid
flowchart LR
 I[After原图] --> C[分类预处理]
 C --> E[冻结Effort派生分类器]
 E --> Y[原始真假Score / Logits]
 I --> G[整图Letterbox224 / 固定像素标准化]
 G --> V[健康冻结CLIP ViT-L/14]
 V --> P[256个1024维Patch / 16x16]
 P --> H[1x1 Conv1024-128 / ReLU / 独立输出头]
 H --> S[Sigmoid Soft Response]
 B[BASS连续目标 / coverage / availability] --> L[Masked Huber / 对照损失]
 S --> L
 D[未来DINOv3稠密特征] -.-> F[未来几何对齐与特征融合]
 P -.-> F
```

当前分类和定位可使用不同预处理几何：原分类输入保持原路径，定位用共同Letterbox224。不能用整图Target直接监督native face-aligned缓存；同图尺寸相同也不等价。原始Detector派生自Effort，**公司模型不等于作者公开Effort基座**。

定位头实际为Conv1×1 `1024→128`、ReLU、Conv1×1 `128→1`。多头共享前一级decoder，输出filter独立；五根通道与九通道均已内部训练。输入是相同健康冻结CLIP Patch特征，不是九次视觉编码，也没有DINOv3融合。

## 已实际训练的设计

|内部实验|监督/损失|
|---|---|
|S1|RGB Raw，Huber|
|S2|RGB Norm，Huber|
|S3A|RGB Norm，Train-only前景加权Huber|
|S3B|RGB Norm，前景/背景分区均衡Huber|
|S4|SSIM Norm，Huber|
|S5|DF2 Raw，Huber|
|M1|RGB/SSIM/DF2/DCT/Wavelet五根Norm通道|
|M2|九通道Norm，包含派生依赖|

八组内部均为冻结Backbone/分类器，只更新定位头，各20 Epoch、Batch32、AdamW、LR1e-4、seed1202、gradient clip1、Huber delta0.1。旧代码固定物理GPU2属于旧有界实验门禁；个人版需新配置选择单卡，不能在原项目取消保护后复用。

Loss以`coverage × availability`屏蔽padding/缺失通道，Sigmoid输出拟合原连续目标；前景阈值只定义加权区域，不把目标二值化。按通道有效权重归一后合成Loss，某通道全缺失不参与。Checkpoint只按Val选择，Test和25个Identity/Natural Control只评估。

## 分类保全与已知模型问题

内部3400图分类回归Score/Logits与原基线逐位一致，说明独立定位分支没有改变该条分类路径，不说明分类变强，也不等同所有官方部署前处理数值等价。

内部epoch016有4个活跃condition_basis含NaN，原代码会sanitize激活。定位绕开该病支路，仅取健康CLIP；没有修复/解冻原权重。该内部权重不在本次公开代码交付中，也不能当作健康公开基座。个人版应使用已核实的作者公开模型或公开-only重训，并重新做有限性、严格加载和分类回归。

## Benchmark

分类固定FAKE正类：保存GT、原分数、预测、无效状态，计算BA/AUC/Fake Recall/Real FPR/Precision/F1/Coverage。视频使用事先约定的帧聚合，图片与视频分母不混合；跨Generator/跨Dataset分别报告。测试集不选阈值或Checkpoint。

定位：coverage加权L1/Huber/Pearson及固定阈值IoU/Dice/Mask F1/区域覆盖。Dice与Mask F1在本实现二值面积口径下相同，不能算两份独立收益。双空IoU/F1、常量相关系数等未定义分母保留N/A和defined N；缺失通道不补零参与评分。

区分三种Coverage：数据/预测可用率、Patch有效覆盖率、阈值前景的参考区域覆盖。原脚本的`reference_coverage`为交集/参考前景面积，`reference_area_coverage`为参考前景/有效面积；报告必须附定义。

定位数值相对于BASS弱目标时称“响应一致性”，有独立像素GT才能称真实定位准确率。必须与零响应、Train-only mean、Control、面积和来源分组一起分析。

## 当前结论与后续

内部RGB Norm部分配置优于Train均值，但趋零、通用人脸先验与来源差异仍需检查；五头在共同通道L1上未见九头统一优势。全部内部空间指标依赖弱参考，FF++内部样本全在Train，不能提供其独立定位泛化结论。

已实现：单/多通道监督与冻结头训练。未实现：CLIP+DINOv3融合、部分解冻、分类/定位联合Loss与公开未知攻击鲁棒性收益。DINOv3网格/分辨率和CLIP必须共坐标对齐；先做独立单模型表示对照，再决定融合，不能把未来框图写成已有模型。

恢复步骤见[HANDOFF](../../HANDOFF.md)和[环境说明](../../docs/environment_guide.md)。已提供`cache_clip_features.py`、`train_localization.py`和`evaluate_classification.py`。临时合成缓存实际完成CPU优化/保存/选Checkpoint/评测；公开模型和真实数据未执行。当前不支持自动训练Resume，不覆盖已有Run。
