# DeepTrace 个人 AutoDL / RTX5090 工程交接 · 1208

## 当前交接结论

已完成Project01、BASS和DeepTrace精选实现的移植；公司许可由用户于2026-12-08明确确认。源码可在本仓库阅读和用合成数据进行CPU回归；公开模型真实Smoke与RTX5090验收仍需在个人机器完成。没有搬运公司业务数据、Map/特征、内部Detector权重/Head、旧Run、密钥、镜像或Project03。

研究主线为**可控攻击构建→配对空间弱监督→检测/定位学习→未见攻击鲁棒性评测**。当前学习代码是冻结CLIP缓存上的定位头训练，不把未来联合训练和DINOv3融合写成已有能力。

## 目录与接手顺序

|目录|内容|
|---|---|
|project1_deepfake_attacker|三种换脸、LivePortrait静态数值编辑、八种Modifier、Source规则/调度、Gate、隔离worker|
|project2_deeptrace/bass|九通道Raw、Train-only Norm、共同几何/Patch、HiFi/Omni参考协议、Gallery|
|project2_deeptrace/detector|冻结特征单/多头、三种损失、验证集选Checkpoint、弱参考指标与分类成绩重算|
|shared/src/drsf_common|SHA绑定、原子独占写、JSON/JSONL/NPZ接口|
|scripts|配置化CLI、环境/下载规划、原模型worker和离线导出工具|
|tests|数值、几何、缺失性、防覆盖和合成CPU训练测试|

先读[训练数据与评测用途总对照](docs/data_training_and_benchmark_handoff_1208.md)和[公共分类Benchmark](evaluation_benchmark/README.md)，再读三个子项目README以及[模型](docs/model_weights_guide.md)、[数据](docs/dataset_guide.md)、[环境](docs/environment_guide.md)及[迁移清单](docs/migration_manifest.md)。

## 1. 克隆与个人目录

```bash
git clone https://github.com/KJHkong/DeepTrace_bishe.git
cd DeepTrace_bishe
python scripts/check_environment.py
python scripts/smoke_test.py --level packaging
```

推荐把数据/权重/输出置于`/mnt/data/DRSF/{data,weights,external,outputs,envs}`，与Git代码分离；AutoDL实际数据盘可能是`/root/autodl-tmp`，可自行设置等价根目录并修改配置。仓库示例是个人路径占位，不依赖公司目录。不要上传此数据根目录。

## 2. 环境与5090

核心候选环境为Python3.12、Torch2.8.0/TV0.23.0 CUDA12.8；安装脚本默认只输出计划，个人选定新环境后才加`--execute`。这是目标方案，尚非5090已验lockfile。

```bash
conda create -n deeptrace-core python=3.12 -y
conda activate deeptrace-core
bash scripts/setup_environment.sh
bash scripts/setup_environment.sh --execute
python scripts/check_environment.py
# 仅在自己的空闲卡，才真实执行小CUDA核：
CUDA_VISIBLE_DEVICES=0 python scripts/check_environment.py --gpu
```

生成器、DF2、HiFi/Omni分别用独立环境；旧CUDA/MMCV/TRT轮子不能因5090驱动新就当可用。串行单卡；程序不杀其他进程。NISP和业务Detector的镜像另见[兼容说明](docs/container_services_5090_1208.md)，精确镜像/历史启动命令在本机私有补充中；不能将旧`docker start`视为新机器可直接恢复。

## 3. 公开模型和数据

```bash
bash scripts/download_public_weights.sh --list
bash scripts/download_public_weights.sh --model clip_vitl14
# 阅读组件条款后在个人机显式下载：
bash scripts/download_public_weights.sh --model clip_vitl14 --execute --accept-terms
```

只对已核实HF revision提供自动计划；SimSwap、BlendFace、DLIB、DF2定位头、HiFi/Omni等使用指南中的作者入口。DF2 HF Preview本身不含完整定位头；不要混Preview/Release。公开Effort当前精确下载未重新核实，标记缺口，不拿内部epoch016替代。

**个人训练数据尚未逐样本冻结，下面是来源和构建方案，不是已经取得的训练Release。** 优先少量FFHQ合法图片构造配对，再取FF++已许可Train同帧源/伪视频建立公开训练。官方Val只作选择，Test保留最终评测；不要将全部FF++数据都作为训练。MMTT/VLFFD、CelebDF/DFDC/DF40用途、来源、申请和许可证见数据指南。先按源图/目标图/身份/视频的已知连接建组再划分，SHA不重复不等于无身份泄漏。未见Generator/跨Dataset Test最后一次使用。

## 4. Project01最小真实Smoke

编辑`project1_deepfake_attacker/configs/workers.example.json`另存个人配置，填真实环境Python、作者源码和权重路径。`configs/tasks.example.json`展示输入格式；示例图片不存在，必须替换为自己有权使用的图片和源连接分组。BlendFace还需含`compute_transform/crop_image`的已核实FFHQ对齐辅助文件，当前未重新分发该外部辅助实现，不能靠近似对齐冒充等价。

```bash
python scripts/attacker.py --tasks /mnt/data/DRSF/tasks.json \
  --config /mnt/data/DRSF/workers.json --output /mnt/data/DRSF/outputs/attacker_smoke_01
```

执行前用`python scripts/inventory_weights.py --root <该模型完整权重目录> --output <权重Manifest.json>`建立实际文件SHA清单，在Worker配置`weight_manifest`指向它（含所需检测/识别/Parsing附属权重）。加载前逐文件复核，不以模型目录名称代替权重身份。

每个Generator先一张；输入原字节快照、SHA、独立job/attempt/result、失败与Gate均保存。缺Worker/缺源规则证据是BLOCKED_PRE_SEND；超时是UNKNOWN_OUTCOME，不自动重试。未知人脸证据是Review。Detector目前关闭且只应附带测量，不能按其分数筛掉生成图。

Editing可显式指定冻结action/level；需要自动规则时仅接受真实SHA-bound观察值，不伪造NISP响应。当前个人版与完整旧生产调度恢复不作同等声明，特别是内部Source Analyzer服务没有打包。输出`pairs.jsonl`只列Gate保留样本：换脸Before=Target，Editing Before=Source。完整`tasks.jsonl`保留失败，防止成功样本口径隐藏失败。

## 5. BASS恢复与九通道

```bash
python scripts/bass.py generate --pairs /mnt/data/DRSF/pairs.jsonl \
  --output /mnt/data/DRSF/outputs/raw_01
python scripts/bass.py fit-targets --raw-run /mnt/data/DRSF/outputs/raw_01 \
  --output /mnt/data/DRSF/outputs/targets_01
python scripts/bass.py gallery --raw-run /mnt/data/DRSF/outputs/raw_01 \
  --output /mnt/data/DRSF/outputs/gallery_01
```

最小无模型运行只有RGB/SSIM/DCT/Wavelet四根；DF2、H1/H3、ROI派生缺失必须N/A，不能称完成九通道。`--df2-artifacts`和`--roi-artifacts`显式传入原生After坐标、SHA/Checkpoint绑定的实际结果才补齐9。完整接口见[Adapter指南](docs/algorithm_adapter_guide_1208.md)。

Raw先融合，逐通道Train正响应P95拟合固定Norm，再共同Letterbox224、有效域权重汇聚16×16。Train有效正样本不足时Norm未校准，Raw仍可用；训练loss分别使用对应可用性。Train/Val/Test不共享拟合统计。样本来源组跨Split、像素/Map尺寸错位或SHA不匹配立即拒绝。

CPU ROI worker需要SimSwap作者Parsing模块、79999和ResNet18，Haar唯一人脸，可选择HOG fallback；无法确定框不猜补。DF2保持严格Preview源码/Checkpoint绑定和官方1024→原图Logit恢复；输入stdin JSONL，先READY再发送`image/sha`，详情见Adapter指南。两者尚未在5090真实加载验证。

HiFi/Omni使用独立环境的`reference_worker.py`，按实际Checkpoint/After身份导出；`merge_reference_artifacts.py`合并同图参考后运行：

```bash
python scripts/bass.py evaluate --raw-run /mnt/data/DRSF/outputs/raw_01 \
  --references /mnt/data/DRSF/references.jsonl --output /mnt/data/DRSF/outputs/evaluation_01
```

D1/D2只用HiFi/Omni，DF2不自评分；D3只作互补诊断；D4无独立GT继续N/A。Gallery固定[0,1]Raw色阶，不逐图Min-Max，不当模型预测GT。

## 6. 冻结公开CLIP特征与定位头训练

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/cache_clip_features.py \
  --dataset /mnt/data/DRSF/outputs/targets_01/dataset_manifest.jsonl \
  --clip /mnt/data/DRSF/weights/clip_vitl14 --device cuda:0 \
  --output /mnt/data/DRSF/outputs/clip_01
```

使用公共CLIP ViT-L/14 **224**；共同几何的224图→1024×16×16 Patch缓存，去CLS、冻结模型。该公共CLIP不是公司适配CLIP的数值等价替代；个人新实验单独记录。脚本只读本地权重，不自动联网补件。

修改`project2_deeptrace/detector/configs/{S1_rgb,M1_five,M2_nine}.example.json`的Manifest/缓存路径，另存个人配置；Raw/Norm、Loss和固定Loss预算显式声明。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_localization.py \
  --config /mnt/data/DRSF/train.json --output /mnt/data/DRSF/outputs/head_01
```

原单/多头和Huber/加权/分区Loss已迁移，AdamW、有限梯度、clip1、Val选Checkpoint、Train均值/零基线和Test指标可执行。分类器未被加载或更新；没有分类性能提高证据。当前移植CLI使用新Run独占目录，**不提供自动训练断点恢复**；不要绕过已有目录保护。自行新增恢复需绑定输入/配置/Checkpoint并测试，不能宣称继承旧固定实验恢复语义。

分类连续分数重算：`python scripts/evaluate_classification.py --help`。仅对真实保存预测计算BA/AUC/Recall/FPR等；没有Effort推理入口时不制造结果。该旧重算接口的视频聚合约定四帧完整性，部分帧不补齐；它不是新公共Benchmark的32帧协议。正式公共分类评测用[evaluation_benchmark](evaluation_benchmark/README.md)的独立Runner和冻结处理版本。

## 7. 测试与验收层级

核心环境：`CUDA_VISIBLE_DEVICES='' python -B -m unittest discover -s tests -v`；实际迁移机因Pydantic/科学库分属环境，分组执行，真实命令/计数见`docs/validation_1208.md`。所有数值测试使用临时合成图/特征，不能当成模型推理或定位成绩。`smoke_test --level pipeline`即便接口就绪也退出3，表示仍需真实模型/数据Smoke，不能单靠它宣称端到端模型已复现。

个人机依次验收：基础CUDA核→各生成器一张→RGB/SSIM与记录几何→DF2/ROI严格加载→九通道与N/A→公共CLIP缓存→单头训练→五/九头同预算→负对照→独立GT/未见攻击。每阶段保存版本、权重/输入/配置SHA、耗时、失败与未定义分母。先小样本再扩展。

## 8. 历史结论与研究计划

内部10K已完成的工作包括单头S1/S2/S3A/S3B/S4/S5及五/九头M1/M2；八组使用冻结特征，分类路径回归未变。内部FF++样本均在Train，因此不提供其持出定位泛化结论。既有9通道是弱响应学习，不能叫独立像素GT。

后续：公开数据重新分组与Norm、同预算单/多头、独立空间真值和未知Generator验证；再做CLIP与DINOv3独立表示对照、网格对齐/融合、有界部分解冻和分类+定位联合Loss。DINOv3融合/联合训练尚未实现。跨视频/身份泄漏、教师训练重叠、压缩捷径、人脸先验与趋零塌缩都需控制。

用户决定研究方向与授权；网页GPT辅助方法和实验设计；服务器Codex按当前代码实施、验证和保留证据。建议不是实验结果。下一窗口先读本文件及MIGRATION_STATE，不重写历史成绩、不搬业务数据、不用原公司GPU编号或密钥。

## 9. 公共分类Benchmark补充 · 1208

DFCEB-v1.0-processed32已完成本地限定版本验收，公开代码/协议/模板已提交。它复用作者人脸帧、最多32帧，保留缺失；不是原视频端到端或完整Effort七库八方法复现。媒体和本机清单不随Git发布，个人服务器需要自行取得并生成SHA绑定。训练/生成素材、定位弱监督、分类训练、Val与最终Test用途见[总对照](docs/data_training_and_benchmark_handoff_1208.md)。若训练用了InSwap/BlendFace/SimSwap，对应DF40切片不能再称该模型的未见方法。

## 10. DFCEB V1.1八方法与双模型接口 · 1209

本轮公共分类评测入口为[evaluation_benchmark](evaluation_benchmark/README.md)，新协议位于`protocols/v1_1/`，旧v1三方法协议保持原版本。L1 FF++700，L2三跨库8651/8947可用，L3八方法2193/2240可用；L4只在公司本机用显式私有清单执行，具体业务数据/路径/模型实现/日志不迁移。八方法均完成真实链路Smoke，仍保留InSwapper22F、e4s25F和DFDC296缺失；不是完整无缺发布。

普通Detector原始logits桥接、Intern-Decision2B/4B Base决策Token logits均接同一Runner；显式全局field，不能平均区域判决。真实LoRA权重和新Region-Decision改进结构尚需各自验收，不能用Base Smoke替代。本人训练数据仍需另行冻结；训练用过的Generator不能再称该任务分支未见。

个人机需自行取得公开媒体、模型与原索引，用八方法Registry生成L1/L2/L3清单。运行显式指定对应`--layer`和`--protocol protocols/v1_1/...yaml`，不把旧四帧重算或默认v1协议混作新32帧版本。CUDA/Triton/编译器按个人硬件适配；旧3080Ti工具链不能当RTX5090兼容保证，目标5090仍未实机验证。
