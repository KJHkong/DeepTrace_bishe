# DFCEB — Public DeepFake Classification Evaluation Benchmark

面向 DeepTrace、攻击生成研究及其他分类模型的公共评测框架。首版协议为 **DFCEB-v1.0-processed32**：固定作者预处理人脸序列、最多32个时间位置、逐帧连续 FAKE 分数、严格视频级平均。论文使用时必须写明此处理版本及实际覆盖，不能等同原视频端到端复现或完整 Effort 成绩。

本目录仅含 Public Cross-Dataset / Public Cross-Method 代码、协议、空模板与说明。数据和模型需按上游条款自行取得。当前没有附带正式模型排行榜、媒体、预训练权重或机器本地清单。

|入口|完整计划或本版本范围|说明|
|---|---:|---|
|FF++ c23 Test|140 REAL + 560 FAKE|4方法，同域控制；不含FaceShifter|
|Celeb-DF-v2|178 REAL + 340 FAKE|官方518清单|
|Google DFD derived|363 REAL + 3066 FAKE|上游名义3068F；本处理分发少2F，未定位其ID|
|DFDC labeled Test|2500 REAL + 2500 FAKE|该预处理分发可见2315R/2389F；缺185R/111F；不是DFDCP|
|DF40 FF BlendFace|140 REAL + 140 FAKE|共享FF++真实参考池|
|DF40 FF InSwap|140 REAL + 140 FAKE计划|该分发118F可用，22F缺失|
|DF40 FF SimSwap|140 REAL + 140 FAKE|不混入CDF域|

相对于 Effort：当前是3/7跨库＋FF++控制、3/8跨方法。每个模型的“未见”资格须另审训练、Teacher、预训练暴露，数据清单固定并不能证明模型没有见过数据。

## 在个人机器恢复

```bash
git clone https://github.com/KJHkong/DeepTrace_bishe.git
cd DeepTrace_bishe/evaluation_benchmark
python3.10 -m venv .venv-benchmark
source .venv-benchmark/bin/activate
python -m pip install -r requirements.txt
# 如使用TorchScript或运行含Torch的接口测试，再安装适配硬件的Torch；见环境文档。
python scripts/check_environment.py
```

1. 按[数据指南](docs/dataset_guide.md)自行申请/下载测试部分和作者划分，不必整库拉取。
2. 将`configs/paths.example.json`另存`configs/paths.local.json`，只修改自己的根目录。推荐数据放`/mnt/data/DRSF/datasets/`，Git不跟踪媒体。
3. 构建新的本机清单并审计所选帧；输出目录必须不存在：

```bash
python scripts/build_local_release.py --roots configs/paths.local.json --output manifests/releases/local_01 --workers 1
python scripts/inspect_release.py --release manifests/releases/local_01
```

完整性收据在`integrity/receipt.json`；逐帧SHA、尺寸、原格式、EXIF及失败在`integrity/units.jsonl`。两个`*_planned.jsonl`保存独立成员计划；运行时用构建器自动输出的`cross_dataset_bound.jsonl`与`cross_method_bound.jsonl`，见[协议](docs/evaluation_protocol.md)。禁止把不带帧绑定的成员计划直接用于推理。

4. 自备授权的真实分类模型。TorchScript示例必须按模型训练预处理与输出语义修改；或按[Adapter接口](adapters/README.md)接作者模型。示例路径不是可用权重，不自动用随机网络或CLIP特征冒充Detector。
5. 明确训练暴露、独立校准/固定阈值后运行：

```bash
python scripts/run_benchmark.py --manifest manifests/releases/local_01/cross_dataset_bound.jsonl --roots configs/paths.local.json --adapter configs/classifier.local.json --output predictions/model01_cross_dataset --bootstrap 2000
python scripts/run_benchmark.py --manifest manifests/releases/local_01/cross_method_bound.jsonl --roots configs/paths.local.json --adapter configs/classifier.local.json --output predictions/model01_cross_method --bootstrap 2000
```

每个库/方法独立输出AUC/AP、混淆矩阵、Coverage、失败及组bootstrap区间，不把共享REAL重复累加成大样本。命令默认CPU、串行、无自动重试、拒绝覆盖；每次模型调用前核验图片SHA。

## 文档与验证范围

- [概览](docs/benchmark_overview.md) · [数据和下载](docs/dataset_guide.md) · [统一协议](docs/evaluation_protocol.md)
- [指标/阈值](docs/metrics.md) · [AutoDL / RTX5090环境](docs/environment.md) · [模型恢复](docs/model_adapter_recovery.md)
- 测试：`python -B -m unittest discover -s tests -v`。CPU接口/合成视频测试不是模型检测成绩；目标RTX5090尚未实机验收。
- 计划80–120GiB用于选定预处理测试数据、临时余量及小模型；不是精确包大小。原视频全集、双份归档及VLM大权重另计。
- 后续补DFDCP/DFo/WDF/FFIW及五个DF40方法时升级数据版本；不覆盖旧清单，不调最终Test阈值，不重抽有利样本。
