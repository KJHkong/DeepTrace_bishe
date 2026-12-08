# 公开模型与权重清单 · 1208

本轮只核验公开页面、README/许可证、轻量元数据及部分HEAD；**没有下载权重正文，没有验证新机器加载**。完整13项机器清单见[public_models.json](../configs/public_models.json)。推荐根目录`/mnt/data/DRSF/weights/`。

|资产|官方代码/下载入口|准确变体与依赖|许可/当前状态|
|---|---|---|---|
|InSwapper|[InsightFace](https://github.com/deepinsight/insightface) / [作者示例](https://github.com/deepinsight/insightface/tree/master/examples/in_swapper)|`inswapper_128.onnx` + buffalo_l检测和身份编码。不能换其他ArcFace嵌入后冒充等价。|代码MIT；预训练人脸模型研究用途与inswapper单独许可说明，不能一律当MIT。官方示例已标不再维护；二进制未下载。|
|SimSwap|[代码](https://github.com/neuralchen/SimSwap) / [准备指南](https://github.com/neuralchen/SimSwap/blob/main/docs/guidance/preparation.md)|224/people的`latest_net_G.pth`、`arcface_checkpoint.tar`、Parsing79999与人脸检测。512 beta是另一配置。|CC-BY-NC4.0；按作者Drive目录取`checkpoints.zip`与ArcFace，不从不明镜像补文件。|
|BlendFace/BlendSwap|[代码](https://github.com/mapooon/BlendFace) / [作者换脸Checkpoint](https://drive.google.com/file/d/1ssTKnNVGomtrtPl57EOGzKNz62bh6mSs/view?usp=sharing)|`blendswap.pth`；身份encoder单独权重不等于换脸生成器。另需FFHQ对齐、DLIB68及检测依赖。|CC-BY-NC-SA4.0；作者链接已核对，文件正文未测。|
|LivePortrait|[代码](https://github.com/KlingAIResearch/LivePortrait) / [权重](https://huggingface.co/KlingTeam/LivePortrait)|Human base4模块、stitching/retargeting、landmark和insightface。固定HF revision见JSON，不默认下载animals。|主体MIT；随附InsightFace保留原条款。NISP不包含其中。|
|公开Effort|[作者入口](https://github.com/YZY-stack/Effort-AIGI-Detection)|公开分类基座/官方Checkpoint；不能用内部epoch016替代。|检索索引可见历史发布说明，但本轮直接README获取未成功，当前精确下载和许可待核实；不生成猜测命令。|
|CLIP|[代码](https://github.com/openai/CLIP) / [ViT-L/14权重](https://huggingface.co/openai/clip-vit-large-patch14)|224版，hidden1024，16×16空间Patch；不取336版。|上游MIT、遵守Model Card；HF revision`32bd64288804d66eefd0ccbe215aa642df71cc41`已核对。|
|DF2 Preview主模型|[代码](https://github.com/inclusionAI/DefakerOne2) / [HF](https://huggingface.co/qcf568/DefakerOne2)|为复现选择历史revision`fc730e5e8eabad21fd3aecf3c64a34d2bf8cd86f`的`preview/*`，不要混release。|作者代码/权重Apache2.0，组件条款各自保留；该HF文件树没有seg_head/vit_head。|
|DF2定位附加资产|[ModelScope作者仓库](https://www.modelscope.cn/models/DanceText/DefakerOne2) / 官方`segmentation_infer.py`|`preview/seg_head.pth` + `preview/vit_head/*` + Preview视觉主模型。独立定位分支包含DINO组件，不能只拿分类模型充数。|seg_head旧revision`027f2ea4e93c072542f37c0c63267823e6ef5edc` HEAD超时，未确认当前可下载；vit_head旧revision`9aa0b6182bc279ad871e736978c8935f632a1090`六项HEAD200。未实际下载/strict-load。|
|BiSeNet19/ResNet18|[作者代码](https://github.com/zllrunning/face-parsing.PyTorch) / SimSwap准备指南所链Parsing权重|79999_iter.pth、ResNet18初始化；提供Face/Boundary预测先验。|代码MIT；权重与训练数据条款另审。|
|HiFi-IFDL general|[代码](https://github.com/CHELSEA234/HiFi_IFDL) / [作者general权重目录](https://drive.google.com/drive/folders/1v07aJ2hKmSmboceVwOhPvjebFMJFHyhm?usp=sharing)|HRNet、NLCDetection general750001与对应center。区别于另一组专用localization权重。|代码MIT；原权重/数据条件另核。历史固定commit`0ca70d651087bb09959dec583947031c47d30209`。|
|OmniFD spatial|[代码](https://github.com/haotianll/OmniFD) / [作者权重目录](https://drive.google.com/drive/folders/1Bh8FbF-jiyPtgr7-URNuGAOJhi8kZSEC?usp=sharing)|`omnifd_swin-s_50k_forgerynet.pth`，保持空间模型/后处理语义；非其他任务头。|代码MIT；预训练组件/数据条款另审。历史commit`4aa16ec6ac4d8ab18f38858bea012c580ed33823`。|
|DLIB68|[官方模型目录](https://github.com/davisking/dlib-models)|68点shape predictor，用于既有FFHQ对齐，独立于dlib程序库。|模型/iBUG训练数据限制另审；本轮只列入口，未完成该模型独立下载核验。|
|DINOv3（未来）|[官方代码与申请](https://github.com/facebookresearch/dinov3#pretrained-models)|Variant尚未冻结；访问申请后获官方URL，或接受对应HF门禁。|自定义DINOv3协议，不是MIT；按个人身份申请，Token只通过安全环境/登录使用。|

自动辅助只覆盖已核实、固定revision的HF资产，默认只打印计划：

```bash
bash scripts/download_public_weights.sh --list
bash scripts/download_public_weights.sh --model clip_vitl14
bash scripts/download_public_weights.sh --model liveportrait
bash scripts/download_public_weights.sh --model df2_preview
```

在个人实例阅读全部组件条款后，才加`--execute --accept-terms`。其他资产返回`MANUAL_ONLY`，用上表作者入口按版本下载、记录文件SHA。HF/ModelScope账户或DINO授权需要本人申请；不读取/复制当前开发机凭据，不把Token写命令、配置或报告。

加载时必须绑定实际变体、完整文件集、SHA、源代码commit和预处理。不要自动下载不明缺件、忽略Checkpoint缺键或把主分支新权重和历史定位Head混用。DF2旧seg_head预期SHA为`847b0faa493187eb3a373ce8e1299fb487870169549fa1576bdac9d1a3947438`，这个公开分发文件的历史身份不证明本轮已重新取得它。
