# 训练数据与公共评测交接核对 · 1208

**当前状态：公共分类评测协议已冻结并随代码发布；个人服务器的训练数据只有来源建议与构建接口，尚未形成已下载、逐样本冻结的训练 Release。** Git仓库不附带训练/测试媒体、配对Mask、特征缓存、模型权重或机器本地清单。Clone代码不能等同取得数据。

## 1. 各条路线究竟用什么数据

|用途|数据来源/输入|划分与处理|目前交付状态|
|---|---|---|---|
|Project01生成素材|按许可取得的小批量FFHQ等公开Real，或已获准的FF++ Train来源|先建立Source/Target/identity/video关联组，再分Train/Val/内部留出并生成；同一源的多次生成/Modifier不能跨Split|生成代码、权重与数据获取指南已交付；个人素材成员、数量及分组尚未冻结|
|公开分类模型训练起点|FF++ c23四类方法：Deepfakes、Face2Face、FaceSwap、NeuralTextures，与对应REAL|以官方Train为训练、官方Val作选择；官方Test保持最终同域测试。先不把额外跨库Test当训练补料|恢复建议；没有在个人机下载、抽帧或训练；本人模型的训练Manifest仍待构建|
|DeepTrace定位头训练|公开数据构造的Before/After配对＋BASS弱响应＋冻结公共CLIP特征|Before：Swapping用Target，Editing用Source；来源组先分Split。Norm只拟合Train，Checkpoint只按Val；固定Test不参与调参|配对→Raw/Norm/Patch→特征缓存→单/多头训练接口已交付；个人真实配对/Mask/缓存/训练Release未冻结|
|补充Mask/文本研究|MMTT、FFTG/VLFFD等|先追上游FF++及其他来源，排除评测成员和已知关联，再决定是否进入训练；不按标注文件名就认定独立|可选候选；并非默认已经纳入训练。差分/教师Mask是弱参考，不是独立像素GT|
|最终公共分类评测|DFCEB-v1.0-processed32|FF++同域控制、CDF-v2/DFD/DFDC跨库、DF40 FF域三方法；固定成员、最多32帧和失败分母|通用协议/代码/模板已发布；媒体需本人申请下载，按本机文件重新生成SHA清单|

历史内部10K及内部已训练定位头属于既有研究记录，**不是个人仓库中可直接使用的训练资产**；其图片、Map、Norm、特征和Checkpoint均未迁入。个人公开实验需要自己的新Release，不沿用历史数值作为新实验结果。

## 2. FF++ 的 Train / Val / Test 不混用

官方源视频ID数为 **Train720 / Val140 / Test140**，经本轮元数据核对三集合无源ID交叉。当前公共评测用Test的140 REAL及四方法各140 FAKE，合计700。Train和Val用于个人训练/选择时，必须独立生成自己的Manifest，不能从Test中随机抽帧“再划训练集”。

这些数字是官方**源视频划分**，不是已经构造好的个人训练图片/配对数量。训练帧数、配对规模、生成器比例、类别配比和身份闭包尚未冻结；按实际可用媒体、资源和研究对照另建配置。官方源ID不相交不能进一步证明所有身份互不重叠。

项目根目录的`configs/public_datasets.json`是**资源发现/下载说明**；`project2_deeptrace/detector/configs/*.example.json`是**路径及超参数示例**。二者都不构成真实训练数据清单；缺数据或示例路径不存在时不能宣称训练已就绪。

## 3. 最终Benchmark：范围与使用口径

|入口|固定计划|当前预处理版本的有效媒体|
|---|---:|---:|
|FF++ c23 Test，同域控制|140R＋560F＝700|700|
|Celeb-DF-v2官方Test|178R＋340F＝518|518|
|Google DFD derived|363R＋3066F＝3429|3429；上游名义3068F中缺2条ID尚未确定|
|DFDC labeled Test|2500R＋2500F＝5000|2315R＋2389F＝4704；缺296|
|DF40 FF BlendFace|共享140R＋140F|280|
|DF40 FF InSwap|共享140R＋140F|258；缺22F|
|DF40 FF SimSwap|共享140R＋140F|280|

这里是 **DFDC labeled Test，不是DFDC Preview/DFDCP**。当前覆盖为FF++控制＋3/7 Effort跨库、3/8跨方法；尚未覆盖完整7库/8方法。DFD本处理版本有7对同标签REAL整存储序列重复：保留发布成员、共用重采样group，并另给356R的去重敏感性子集；不暗中替换363R父分母。DF40共享REAL不按方法重复累加成独立新视频。

统一入口：[evaluation_benchmark/README.md](../evaluation_benchmark/README.md)。详细[数据申请和布局](../evaluation_benchmark/docs/dataset_guide.md)、[固定协议](../evaluation_benchmark/docs/evaluation_protocol.md)、[指标与阈值](../evaluation_benchmark/docs/metrics.md)、[模型与环境恢复](../evaluation_benchmark/docs/environment.md)。

在个人机按同一处理分发/协议重建`cross_dataset_bound.jsonl`与`cross_method_bound.jsonl`。公司本地软链接、实际绝对路径与逐图清单没有发布；协议名相同不自动证明两台机器媒体字节相同。缺失保持完整计划分母，available/unique-content仅作明确命名的子集。

**最多32帧**是新公共Benchmark协议。根目录旧`evaluate_classification.py`针对已有预测重算的“四帧完整性”属于旧接口的独立配置，不能把它与新DFCEB混称同一个版本。新论文公共分类评测应使用`evaluation_benchmark/scripts/run_benchmark.py`，固定作者人脸帧、逐帧p_FAKE、严格均值、逐库/方法指标、Coverage和组bootstrap；原视频多人脸完整预处理仍需后续单独验收。

## 4. 哪些情况不能称“未见攻击”

“跨方法”是数据切片；是否对模型**未见**，取决于该模型/任务分支的训练、调参和Teacher暴露。

- 若分类器或定位头已经使用Project01的InSwapper/BlendFace/SimSwap输出训练，对应DF40 InSwap/BlendFace/SimSwap不能再宣称该分支从未见过这些方法。仍可评估不同来源上的泛化，但应称已见方法的新数据/跨来源测试。
- 冻结分类器与新训练定位头的暴露记录分别维护，不能用前者未更新来证明后者未见Generator。
- 若采用MMTT/VLFFD或教师输出，先核对上游来源和教师训练数据；不同图片SHA不排除同源视频/身份。不能只删掉Test同名文件就宣称无泄漏。
- CDF-v2、DFD、DFDC和DF40最终测试成员不进入本轮训练/提示词/权重/阈值选择；一旦用于选择就应另设未接触的最终测试协议并升级版本。

每个模型先填写`evaluation_benchmark/registry/model_exposure_template.csv`。Checkpoint在Val选择，Norm只看Train；需要低FPR阈值时使用独立Calibration，不按最终Test最佳F1挑阈值。

## 5. 新机器还缺什么

1. 本人按作者条款取得公开素材、FF++ Train/Val/Test及Benchmark所需测试部分；不用整库下载才可起步。
2. 自己的真实生成器/CLIP/分类器权重与必要外部组件，完成逐模型CPU/单GPU Smoke；目标RTX5090尚未实机验证。
3. 生成个人训练`pairs.jsonl`，固定样本/来源组/Split/标签依据/源与产物SHA/变换链/许可记录；再冻结targets、Train-only Norm和特征缓存。自动分组检查不能替代未知身份来源的证明。
4. 保存训练和评测独立的Release、配置、代码/权重SHA、失败记录及真实结果。不能把示例配置、Mock、合成软件测试或旧内部成绩当新实验。

**交接完整程度：来源、用途、接口、划分原则和公共评测口径已明确；个人训练集具体成员/规模、目标机器媒体、真实公开模型运行环境仍是待办。** 这轮只核实与澄清文档，没有构造新的训练集、改变冻结Benchmark、重新训练或运行评测。
