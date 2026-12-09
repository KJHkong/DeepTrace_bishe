# DF40新增五方法：来源、接入与复现成本核验 · 1209

目标是复用作者已经生成的FF域测试数据；**本轮不运行换脸Generator或训练模型**。八方法注册为BlendFace、InSwapper、SimSwap、UniFace、MobileSwap、e4s、FaceDancer、FSGAN。它是DF40面部换脸方法的选定八方法切片，不等同整个DF40的全部方法。`InSwap/inswap→InSwapper`、`MobSwap/MobileFaceSwap→MobileSwap`、`FaceDan→FaceDancer`保留别名，不把同名Face分析库当ECCV2022 UniFace。

## 方法原始资源

|方法|原论文|官方实现/开源情况|权重入口|未来自行生成的资源与复杂度|
|---|---|---|---|---|
|UniFace|[Designing One Unified Framework for High-Fidelity Face Reenactment and Swapping，ECCV2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136750053.pdf)|[xc-csc101/UniFace](https://github.com/xc-csc101/UniFace)，公开PyTorch代码|作者[swap权重](https://drive.google.com/file/d/1H3DHfld_M5F940bZMuoT_bDkW3tJZvbq/view)，reenact另列；README尚区分统一与独立训练版本|旧Python3.6/StyleMapGAN链路，需独立环境与CUDA兼容验收；作者未给可信统一最小推理显存，本轮未测，不写成“某GB即可”|
|MobileSwap|[MobileFaceSwap，AAAI2022](https://arxiv.org/abs/2201.03808)|[Seanseattle/MobileFaceSwap](https://github.com/Seanseattle/MobileFaceSwap)，公开Paddle实现；DF40表名MobileSwap|作者[Google Drive checkpoint](https://drive.google.com/file/d/1ZIzGLDB15GRAZAbkfNR0hNWdgQpxeA_r/view)，含辅助组件|Paddle2.1.2、InsightFace0.2.1；模型轻量，但旧Paddle与5090兼容不能推定。显存/实测速度N/A。若必须生成，优先小图Smoke；本任务不执行|
|e4s|[Fine-Grained Face Swapping via Regional GAN Inversion，CVPR2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Liu_Fine-Grained_Face_Swapping_via_Regional_GAN_Inversion_CVPR_2023_paper.pdf)|[e4s2022/e4s](https://github.com/e4s2022/e4s)，公开代码|[作者安装指南](https://github.com/e4s2022/e4s/blob/main/INSTALLATION.md)链接[RGI iteration300000](https://drive.google.com/file/d/1cyJTYRO5G4kcugAcgSJ7cMsE96GzV_hq/view)；还需StyleGAN2与Face Parser|Python3.8、GAN反演、Parsing/dlib及可选MMCV，复杂度较高。README的8×A100是训练配置，不能当推理最低硬件；单图生成最小显存未核实|
|FaceDancer|[Pose- and Occlusion-Aware High Fidelity Face Swapping，WACV2023](https://arxiv.org/abs/2210.10473)|[felixrosberg/FaceDancer](https://github.com/felixrosberg/FaceDancer)，公开TensorFlow代码|[作者HF权重](https://huggingface.co/felixrosberg/FaceDancer)，需要本人申请；另需ArcFace和RetinaFace|TensorFlow2.x及Keras自定义层，独立于Torch环境；显存未实测。当前HF模型条款含非商用及审批，代码开源不代表权重已取得或可任意使用|
|FSGAN|[Subject Agnostic Face Swapping and Reenactment，ICCV2019](https://arxiv.org/abs/1908.05932)|[YuvalNirkin/fsgan](https://github.com/YuvalNirkin/fsgan)，官方PyTorch实现；V1/V2必须区分|作者仓库`download_fsgan_models.py`及model guide|作者README列至少11GB NVIDIA显存、CUDA10.1+；多阶段/视频处理依赖较复杂。该要求是作者环境，不保证5090和所有版本直接兼容|

以上只核验作者链接/公开文档，没有下载或执行这些Generator权重；不按重量排除已有DF40评测数据。DF40论文的FSGAN段落含实现引用不一致，不能用它猜归档的确切Generator commit/Checkpoint；以原发布生成数据评测并保留这项上游溯源限制。

## FF域成员与共享REAL检查

依据[DF40原论文](https://arxiv.org/abs/2406.13495)、作者数据说明与本地分发索引逐项核对。五个方法的REAL Test索引均精确等于FF++官方140源视频，可共享同一池；不是仅凭目录名字推定。

|新增方法|分发索引原FAKE Test数|符合本协议FF++140有向Test配对|需特别处理|
|---|---:|---:|---|
|UniFace|140|140|历史只存20视频×4帧，不能冒称完整32帧|
|MobileSwap|858|140|额外718条不属于本协议Test，明确排除并保存ID，不随Test字段直接入评|
|e4s|115|115|相对140个预期配对缺25个索引ID，不猜造标签或补其他视频|
|FaceDancer|140|140|保留正式名称，FaceDan只作别名|
|FSGAN|140|140|历史同样只存20视频×4帧|

本轮已恢复UniFace/MobileSwap/FaceDancer/FSGAN各140条与e4s115条，共675条FAKE；已从完整归档采样并验收，v1.1按缺失声明冻结。新媒体只在独立目录提取，按完整归档序列顺序选最多32帧，ZIP CRC、SHA和Pillow解码均记录；原稀疏4帧候选与旧v1清单保留。

若全部已存在的Test媒体与双模型Smoke通过，可冻结**带缺失声明**的新版本；不能宣称InSwapper缺22、e4s缺25或DFDC缺296已经恢复。原始视频/全部帧、上游face track和模型训练暴露仍需独立披露。
