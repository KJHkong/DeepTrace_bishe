# 环境与RTX5090适配 · 1208

目标起点：Ubuntu22.04、Python3.12、Torch2.8.0/torchvision0.23.0、CUDA12.8、单RTX5090。官方[PyTorch版本页](https://pytorch.org/get-started/previous-versions/)列出该cu128组合，[2.7发布说明](https://pytorch.org/blog/pytorch-2-7/)已宣布Blackwell/cu128支持。**基础轮子支持不等于全部模型、MMCV、自定义CUDA算子或ONNX Provider已适配。**

本轮没有安装目标环境、下载大依赖或占用GPU。现有两套隔离环境实际运行CPU算法/训练测试；不将它们导出为5090安装包。

|部分|已有环境证据|个人5090方案与状态|
|---|---|---|
|Project01调度/API|Python3.11、Pydantic2.10.4、Pillow10.2、NumPy2.1.2、Thrift0.11；GPU Worker隔离|另建轻量环境；旧Thrift/Python3.12构建要测；内部RPC不迁移。尚未安装验证。|
|InSwapper|原使用CPU ONNX、InsightFace及buffalo_l|先CPU真实Smoke；ONNX CPU/GPU版本择一，不能默认CUDA Provider可用。|
|SimSwap/BlendFace|多处旧Torch、依赖特定对齐/Parsing和回贴|各建Worker环境，Torch/cu128并逐项验算；旧Torch1.x CUDA包不直接用于5090。|
|LivePortrait|单独Torch/ONNX环境，数值控制和回贴|按作者环境起步，必要升级对照；NISP为需单独恢复的私有服务，不因LP安装成功而消失。|
|BASS CPU|NumPy/OpenCV/SciPy/SSIM/PyWavelets|`requirements-core.target.txt`仅候选版本；核对数值和几何后形成真实lock。|
|DeepTrace核心|内部原来Torch1.12+cu113冻结特征/独立头|目标Torch2.8+cu128，验证loss/optimizer/checkpoint与特征数值，不携带原NaN分类权重。|
|DF2|独立Python3.12环境；当前作者文档建议Torch2.9/TV0.24、ms-swift4.1.0|单独env按固定源码及Checkpoint验证；不强塞2.8主环境。完整seg/vit_head和DINO/视觉分支还需加载Smoke。|
|HiFi|历史Python3.9、Torch1.11/TV0.12、OpenCV4.7|旧CUDA轮子不支持sm_120；需现代Torch移植与官方数值对照，或明确另行CPU诊断，不能宣称GPU复现。|
|OmniFD|历史Python3.9、Torch2.0/TV0.15.1、MMCV2.0.1|匹配cu128的MMCV/自定义算子需要单独构建/替代验证；不能只把Torch改新。|
|DINOv3|官方独立协议、Transformers/timm接口|未来独立表示实验；未实现融合、未选定Variant。|

安装规划脚本仅处理核心数据/定位环境，不自动安装所有Worker或修改当前服务器：

```bash
conda create -n deeptrace-core python=3.12 -y
conda activate deeptrace-core
bash scripts/setup_environment.sh            # 只输出计划
bash scripts/setup_environment.sh --execute  # 仅在个人选定环境执行
```

需要其他模型时，先在个人环境复制一份独立Conda环境或新建环境，固定依赖、记录`pip freeze`/版本/源码commit及真实Smoke。没有通过测试的子环境不得标记READY。避免将NumPy2与旧C扩展、旧MMCV与新Torch混装。

GPU验证在个人实例上进行：先`nvidia-smi`，确认驱动/显存/空闲，再设置`CUDA_VISIBLE_DEVICES`选择租用卡；`python scripts/check_environment.py --gpu`会真实执行一个小CUDA核。检查返回的设备名、compute capability12.0、compiled arch和kernel结果。当前服务器上只运行过默认无GPU盘点。

个人单卡生成、DF2及训练串行，不沿用公司GPU编号/UUID或多卡并发脚本。首次每模型1–2张，核验显存与坐标后再扩；记录失败，不能静默换模型或低精度假装等价。
