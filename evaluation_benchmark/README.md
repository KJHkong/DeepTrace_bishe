# DFCEB — Public DeepFake Classification Evaluation Benchmark

当前版本为 **DFCEB-v1.1-processed32：八方法，带缺失声明**。V1.0三方法协议和兼容入口保留；新协议位于`protocols/v1_1/`，不能与旧版本混称同一清单。本目录只发布通用框架、协议、配置/Manifest模板和测试，不附媒体、权重、公司模型实现、本机清单或私有日志。

|层|范围|计划|已核验处理分发有效媒体|
|---|---|---:|---:|
|L1 同域|FF++ c23官方Test：140REAL＋四方法各140FAKE|700|700|
|L2 跨库|CDF-v2＋Google DFD derived＋DFDC labeled Test|8947|8651；DFDC缺296|
|L3 跨方法|DF40 FF域八方法，共享140REAL|2240逻辑成员|2193；InSwapper缺22F、e4s缺25F|
|L4 Operational|业务与攻击私有集合|不公开具体成员|只在公司环境显式私有清单执行，不入公共Macro|

L3八方法：**BlendFace、InSwapper、SimSwap、UniFace、MobileSwap、e4s、FaceDancer、FSGAN**。保留InSwap/MobSwap/FaceDan等别名。新增五方法已从完整作者归档选择测试帧并验收，不能把先前UniFace/FSGAN的4帧稀疏子集充作完整处理版本。

DFDC是labeled Test，不是DFDCP/Preview；DFD本版本仍为363R/3066F，与名义发布3068F有两条差异。当前覆盖3/7 Effort跨库＋FF++控制，不能称完整七库。八方法已接入，但不是每方法140FAKE均齐全。

## 新机器使用顺序

```bash
git clone https://github.com/KJHkong/DeepTrace_bishe.git
cd DeepTrace_bishe/evaluation_benchmark
python3.10 -m venv .venv-benchmark
source .venv-benchmark/bin/activate
python -m pip install -r requirements.txt
python scripts/check_environment.py
```

模型环境与统计库可独立；运行含Torch的接口测试前安装适合硬件的Torch，见[环境](docs/environment.md)和[双模型恢复](docs/model_adapter_recovery.md)。示例配置路径不存在，配置创建不等于权重已取得或模型已运行。

1. 按[数据获取](docs/dataset_guide.md)取得本人获准的媒体、FF++官方Split及DF40原分发索引，优先只取所需Test部分，不需整库下载。
2. 另存`configs/v1_1/paths.example.json`和`df40_eight_registry.example.json`为自己的`*.local.json`；修改实际根目录、索引文件和相对前缀。推荐媒体根`/mnt/data/DRSF/datasets/`；Git不跟踪。
3. 在不存在的新目录构建候选：

```bash
python scripts/build_extended_release.py --roots configs/paths.local.json --registry configs/df40_registry.local.json --output manifests/releases/v11_local_01 --workers 1
python scripts/inspect_release.py --release manifests/releases/v11_local_01
```

输出L1/L2/L3独立`*_bound.jsonl`、图像SHA、尺寸/EXIF/时间索引、缺失和重复证据。构建器只产候选，仍需真实RF/各层Smoke与版本验收。每模型填写`registry/model_exposure_template.csv`，不以清单冻结代替无泄漏认证。

4. 自备真实分类器。支持TorchScript、原生Detector logits桥接、Intern-Decision2B/4B决策Token logits及可信插件；可通过常驻单模型子进程隔离环境。没有随机网络/Mock默认成绩。
5. 正式运行时**显式绑定新版本协议**：

```bash
python scripts/run_benchmark.py --manifest manifests/releases/v11_local_01/L1_bound.jsonl --roots configs/paths.local.json --adapter configs/classifier.local.json --layer L1 --protocol protocols/v1_1/ffpp_in_domain.yaml --output predictions/model_L1
python scripts/run_benchmark.py --manifest manifests/releases/v11_local_01/L2_bound.jsonl --roots configs/paths.local.json --adapter configs/classifier.local.json --layer L2 --protocol protocols/v1_1/cross_dataset.yaml --output predictions/model_L2
python scripts/run_benchmark.py --manifest manifests/releases/v11_local_01/L3_bound.jsonl --roots configs/paths.local.json --adapter configs/classifier.local.json --layer L3 --protocol protocols/v1_1/cross_method.yaml --expected-methods BlendFace InSwapper SimSwap UniFace MobileSwap e4s FaceDancer FSGAN --output predictions/model_L3
```

L4只接本机明确私有清单，公开包不含其实值。旧三方法Builder继续兼容，旧默认协议不改写，勿省略新版本`--protocol`后混标版本。所有Run串行、独占新输出，默认不重试。

## 固定规则

作者预处理人脸序列按数值时间ID排序，最多32帧；长序列均匀含端点，短序列全用不补帧。模型之间输入字节/顺序一致，每次派发前校验SHA，各模型使用自己原生预处理。当前不声称完整原视频、多脸track或Effort全部处理链已复现。

逐帧连续p_FAKE，视频为全部已选有效帧均值，一帧失败即INCOMPLETE；错误不填REAL，Coverage保持完整计划。各库/方法分别AUC、AP、BA、Recall、FPR、Precision、F1和混淆矩阵。固定0.5或独立Calibration阈值，不按Test最佳F1选择。

八方法Macro等权，不按样本数加权，不拼接共享REAL；一次来源group重采样同时覆盖各方法，默认2000次95%区间。八方法之一无有效两类结果则完整Macro为N/A，只能另列具名available-method Macro。

MobileSwap原索引Test含718条非目标配对，构建器排除并记录；e4s25条无索引成员保留。DFD7对同标签REAL重复共用group，并有去重敏感性子集。1120个REAL方法切片仍只来自140源视频；不同SHA不能排除身份泄漏。训练用过的方法不能再称该模型的未见Generator。

## 验收和限制

普通真实Detector与Intern-Decision2B/4B Base的公共L1/L2/L3链路Smoke已通过；私有L4的证据仅公司本地保存，不发布成员/日志。Smoke只证明读取→原生前向→连续分数→严格聚合和保存可用，**不是正式模型排行榜**。

软件测试48项通过，包含原30项及新增接口、统计、层隔离等；合成Fixture、独立公式检查与真实模型验收分开。测试命令：`python -B -m unittest discover -s tests -v`。公开复制目录的实际验证另记录，不重复计为96项独立案例。

尚待：真实LoRA权重逐模型验收、新Region-Decision自定义架构的全局/区域接口、完整原视频、多模型训练/Teacher独立性和RTX5090实机验收。可选LoRA加载已实现并离线测试，不表示任何训练LoRA都已实测。原始图片、权重和模型日志由本人按条款获取/生成。

## 文档

- [统一四层协议](docs/evaluation_protocol.md) · [指标](docs/metrics.md) · [数据和下载](docs/dataset_guide.md)
- [双类Adapter与模型恢复](docs/model_adapter_recovery.md) · [环境](docs/environment.md)
- [新增五方法原论文、代码、权重与生成依赖](reports/DF40_ADDITIONAL_FIVE_METHODS_REVIEW.md)

建议先准备80–120GiB用于选定预处理测试数据、临时余量和小模型；这是规划，不是当前作者包精确大小。原视频全集、归档双份或VLM大权重另计。媒体不随仓库发布，公司软链接不能搬到个人机器直接使用。
