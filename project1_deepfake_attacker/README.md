# Project01 · DeepFake Red Team Attacker

日期：2026-12-08。最终Generator/Modifier/Gate/Source规则数值实现已按授权迁入；调度改为配置化单卡串行薄入口。真实作者模型和5090执行尚未验证。

## 动机、攻击与接口

以多生成器和受控后处理构造未见攻击，研究Detector鲁棒性。Swapping保留InSwapper、SimSwap、BlendFace；Editing保留LivePortrait Static的闭嘴→张嘴、张嘴→闭嘴、睁眼→闭眼、正脸→左转、正脸→右转五类数值编辑；未包含闭眼→睁眼或keep_frontal。早期GAN、文本编辑、未采用工具和Web Demo不作为最终默认实现迁移。

输入为有许可的Source，或Source+Target；身份Source与被修改Target必须分清。历史内部接口为 `DualBranchPipeline.prepare → plan_batch → execute`；个人版统一入口为`run_tasks(tasks,config,output)`，通过`scripts/attacker.py`执行。固定配置选工具、动作和档位，不要求用户输入Editing Prompt。批次平衡只在支持动作内进行，不强凑每种动作等额。

```mermaid
flowchart TD
 I[授权图片与角色] --> V[输入快照 / 解码 / SHA / 资源边界]
 V --> R{角色路由}
 R -->|Source+Target| S[InSwapper / SimSwap / BlendFace]
 R -->|Source| A[Source Analyzer]
 A --> Q[Rule Filter 与动作/档位调度]
 Q --> L[LivePortrait 数值控制]
 S --> M[No Modifier 或一个已声明算子]
 L --> M
 M --> G{Gate1}
 G -->|pass| O[成功图与Manifest]
 G -->|reject/review/error| E[失败/待审图与原因]
 O -.-> D[可选独立Detector测量]
```

Modifier核心包括JPEG、Blur、Noise、Resize、Color；原库还有Sharpen、CropPad、Pixelate，公开实验需预先定义是否使用。保存原生成图与最终图的关联，Resize/CropPad必须记录精确几何、插值和有效域。

## Gate与结果语义

Gate1由独立Examiner输出检查项，再由Core判断。必需项包括Artifact访问/完整性、图像解码、安全和最小尺寸、声明的语义约束；需要人脸时独立检查。失败、证据缺失、访问拒绝和执行错误分别记rejected/review/access_denied/error，不能全部压成生成失败或成功。

基础清晰度、亮度和对比度仅是技术统计；Gate1不证明身份保持、动作完成、业务分布一致、Deepfake真实性或攻击成功。源规则的HOG=1 OR LP=1属于受控单人Source策略，不等于生成后Gate1的普遍人脸准入规则。取消的生成后Analyzer不接回。

Detector只作独立测量，不用分数决定是否保留生成图，本仓库不打包公司Thrift服务、镜像或权重；私有镜像恢复另见交接补充。若个人版关闭该测量，须明确改变执行配置，不能假装已跑过Detector。

## 导出与空间监督衔接

输出原字节Real和成功Fake、Review、逐任务CSV/JSONL、参数、耗时、工具/权重/代码版本、源目标SHA、变换、mask/alpha语义及失败原因。Swapping的BASS Before取Target；Editing取Source。Alpha和贴回支持域记录的是生成过程支持，不自动是可见伪造像素GT。

## 恢复方式与依赖

源代码候选包括Core/ArtifactAccess、Generator Registry/隔离Worker、Source Analyzer/规则/Profile、Modifier、Examiner/Gate1及通用导出。仅有旧handoff索引无法独立运行，业务采样/宿主机NISP启动/GPU1–3并发脚本不能作为AutoDL入口。

1. 精选源码/技术文档发布许可已确认；源/目标SHA见迁移清单，业务资产仍排除。
2. 用配置替代权重/源码/输出/环境绝对路径和物理GPU UUID，默认个人单卡串行；保持生成数学不变。
3. 按[模型清单](../docs/model_weights_guide.md)获取公开权重及各自许可，使用公开素材。
4. 分离调度Python环境和Torch/ONNX生成器Worker，不在一个环境混装所有旧依赖。
5. 三种换脸分别做一组公开Source/Target的真实Smoke，核对原生裁剪/alpha/逆变换/画布SHA，再做固定Modifier对照。
6. NISP服务未打包时不能凭空生成观察值；支持显式数值模式或真实SHA绑定观察记录。规则/档位原计算保留；来源服务需另外恢复。

已提供`python scripts/attacker.py --tasks <JSON或JSONL> --config <worker配置> --output <新目录>`。示例见`configs/tasks.example.json`与本目录`configs/workers.example.json`；参数契约和恢复命令见[HANDOFF](../HANDOFF.md)。每个worker真实加载仍需小样本验收，CPU规则测试不算生成恢复。

## 已知限制

旧BlendFace Worker还借用REFace的FFHQ对齐工具、LivePortrait所带InsightFace；即使REFace生成器不迁移，这些必要依赖也要独立许可和定位，不能误删后宣称自包含。HOG/Parsing/InsightFace错误和多脸输入可能影响结果。表情/姿态阈值为内部Pilot启发式，在FFHQ上需重新验证；身份级及跨数据源隔离不由SHA单独保证。
