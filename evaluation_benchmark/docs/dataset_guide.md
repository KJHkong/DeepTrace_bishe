# 公开媒体、划分与下载

公开访问不等于允许再分发；按作者条款申请并保留版本/协议。Git不上传媒体、受限官方清单或其下载凭证。推荐根目录`/mnt/data/DRSF/datasets/`，配置使用数据集内部相对路径。

|数据|作者入口|需要的部分|
|---|---|---|
|FF++ c23|[作者数据说明/申请](https://github.com/ondyari/FaceForensics/tree/master/dataset)|train/val/test.json；Test140 real与四方法各140fake，保留c23；FaceShifter单列|
|Celeb-DF-v2|[作者申请与清单](https://github.com/yuezunli/celeb-deepfakeforensics)|List_of_testing_videos.txt；178R/340F；不要自行重平衡|
|Google DFD|[FF++ DFD官方入口](https://github.com/ondyari/FaceForensics/tree/master/dataset/DeepFakeDetection)|actors real与DeepFakeDetection manipulated；名义363R/3068F；若只有3066F，显式derived版本|
|DFDC labeled Test|[Meta DFDC](https://ai.meta.com/datasets/dfdc/)；[DeepfakeBench预处理入口](https://github.com/SCLBD/DeepfakeBench#data-preparation)|本协议5000计划；该分发metadata.json的is_fake；缺失保留清单。不是DFDCP|
|DFDC Preview / DFDCP（未来）|同Meta原始来源与DeepfakeBench DFDCP分支|独立协议和dataset.json；不把DFDC test重命名为Preview|
|DF40 FF域|[作者仓库](https://github.com/YZY-stack/DF40)|BlendFace/InSwap/SimSwap的ff/frames及FF++官方Test真实参考；其余五方法后续加版本|

[DeepfakeBench作者预处理媒体](https://github.com/SCLBD/DeepfakeBench#data-preparation)可降低原视频裁脸存储成本；包可能很大且布局/许可不同，先核对目录与所需部分再下载，不自动整库下载。精确下载URL不可达时走作者申请，不猜镜像。DF40作者链接若发生变更需重新核验。

## 当前构建器接受的布局

```
FaceForensics++/{train,val,test}.json
FaceForensics++/original_sequences/youtube/c23/frames/<id>/<numeric>.png
FaceForensics++/original_sequences/actors/c23/frames/<id>/<numeric>.png
FaceForensics++/manipulated_sequences/<method>/c23/frames/<id>/<numeric>.png
Celeb-DF-v2/List_of_testing_videos.txt
Celeb-DF-v2/<Celeb-real|Celeb-synthesis|YouTube-real>/frames/<id>/<numeric>.png
DFDC/test/metadata.json
DFDC/test/frames/<id>/<numeric>.png
DF40-preprocessed/test/DF40/<blendface|inswap|simswap>/ff/frames/<id>/<numeric>.png
```

BlendFace接受额外一层`blendface/`。DFD方法名`DeepFakeDetection`。官方/第三方分发可能使用其他标签格式；转换必须根据原文明确映射并保留原标签，不猜0/1。取得原视频时应先用作者固定版本预处理，保存源视频SHA、帧/裁脸/track记录，另建处理版本；不能把不同裁脸当字节一致的已有版本。

## 缺失与独立性

SBI CVPR2022 [补充Table9](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Shiohara_Detecting_Deepfakes_With_CVPR_2022_supplemental.pdf)将DFDC2500R/2500F和DFDCP276R/501F明确分列。GenD WACV2026 [Table1](https://openaccess.thecvf.com/content/WACV2026/papers/Yermakov_Deepfake_Detection_that_Generalizes_Across_Benchmarks_WACV_2026_paper.pdf)在其预处理实验报告DFD缺2F、DFDC缺185R/111F；这与当前分发覆盖相符，但不能据此推断本机每一条缺失的具体原因。

恢复缺失按原ID补，不任意换视频；保持完整计划和具名available子集。标签来自发布记录，不称独立真实性终审。不同SHA无法排除身份/视频来源泄漏。每个模型单独记录训练与Teacher暴露，不以数据已冻结代替无泄漏认证。

## 空间规划

预处理测试部分建议先留80–120GiB（含临时余量及一个小模型），是规划而非已核验包大小。保留归档和展开双份、全原视频、全DFDC、完整DF40或VLM大权重另算。优先选部分下载、原位复用和软链接；切勿把机器间软链接当可携带数据。

## V1.1八方法补充 · 1209

新增UniFace/MobileSwap/e4s/FaceDancer/FSGAN，从完整作者归档序列提取每视频最多32帧，不需运行Generator。原论文/权重入口见[五方法核验](../reports/DF40_ADDITIONAL_FIVE_METHODS_REVIEW.md)。此前UniFace/FSGAN20视频×4帧不能冒称完整处理版本。

五方法REAL Test均核实为FF++140池；MobileSwap原Test858FAKE中718不属目标Test配对，必须排除，e4s仅115/140，余25保留INDEX_MEMBER_MISSING。八方法Registry需要原分发索引，模板不含受限清单；根目录和relative_prefix依本人下载版设置。缺失保留计划分母，不能拿别的视频补齐。

先运行Builder构建候选，再做真实模型RF/各层Smoke和来源独立性准入，才能冻结本机版本。软件流程通过不能当定位/检测性能证明。每个正式模型Run保存实际Prompt/预处理/代码/模型/清单身份、失败和结果。
