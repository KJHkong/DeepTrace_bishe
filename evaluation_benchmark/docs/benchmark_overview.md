# 公开分类评测范围

DFCEB分为两个互不混池的公开层：Cross-Dataset（FF++控制、CDF-v2、Google DFD、DFDC labeled Test）与Cross-Method（DF40 FF域）。FF++训练模型的FF++ Test是同域，不能算Effort七个独立跨库之一。初版三方法是BlendFace、InSwap、SimSwap；剩余UniFace、MobileSwap、e4s、FaceDancer、FSGAN需另取得媒体。

本版本复用作者预处理人脸序列。帧级推理聚合为序列/视频级分数；不是任意静态图混池。原视频、原始face track和预处理器身份未全部重建，必须在论文披露。公开代码固定协议；本机清单由用户数据产生，并带SHA和实际缺失，不能仅凭版本名假定跨机器字节相同。

完整性验收、真实模型Smoke、正式全量指标、目标硬件验收分别记录。当前包不提供新模型正式成绩；unittest的合成输入和固定分数不能当真实成绩。每个待测模型另填`registry/model_exposure_template.csv`；训练或Teacher来源未知时不能宣称无泄漏/未见方法。
