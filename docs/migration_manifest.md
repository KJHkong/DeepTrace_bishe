# 精选迁移与边界 · 1208

发布许可：用户2026-12-08明确表示公司允许Project01、BASS、DeepTrace精选代码/配置/技术文档发布到个人GitHub。[授权范围记录](publication_scope.md)。第一轮历史PENDING审计留在本机，不改写旧证据；本轮已按新授权实际移植。

|部分|本轮实际迁移|保留缺口|
|---|---|---|
|Project01|InSwapper/SimSwap/BlendFace隔离worker、LivePortrait静态数值控制；原Modifier、Gate判定、Source规则/档位调度；输入快照与状态/配对导出|真实模型Smoke/5090、外部FFHQ对齐辅助文件、NISP真实观察来源；内部服务不打包|
|BASS|四种差分根、DF2定位worker与严格资产接口、ROI公式、Raw H1/H3及ROI派生、Train-only Norm与共同Patch几何、独立参考指标及Gallery|外部模型真实加载/兼容；真实像素GT D4=N/A|
|DeepTrace|单/多定位头、原Loss/空间/分类指标，缓存训练、Val选Checkpoint、均值/零对照、公共CLIP缓存入口|公共Effort精确发布未核实；分类器/权重未迁入；联合训练/DINOv3未实现|
|资源/交接|13项公开模型与7类数据来源/条款/下载计划、分环境方案、个人单卡命令、私有镜像补充|自动下载只支持已核实HF revision；不冒称所有权重可直接自动恢复|

## 来源与修改

[source_manifest_1208.json](source_manifest_1208.json)逐项列component、源相对位置/源SHA、目标相对位置/目标SHA、选择符号与变更。原业务绝对路径、账户、宿主机地址与改写前敏感字符串留在本机私有审计，不随Git提交。

- 原生成器数学、Modifier参数、RGB/SSIM/DCT/Wavelet、归一化/几何、Localization Head/Loss/指标保留；新个人版入口用配置替代公司路径、物理GPU及跨工程依赖。
- 原Source/批次生产外壳没有整体搬运；个人`run_tasks`是新的串行薄适配，不能声称已完全恢复原批次调度/恢复机制。
- `TrainingData`适配：Raw可用性与Norm拟合可用性分离；训练缓存入口复核来源组/图片SHA跨Split及重复feature ID；损失数学不改。
- DF2不引入Project03的覆盖校验，使用独立key/shape严格检查；源码/Checkpoint/input SHA显式校验不受Python `-O`跳过；没有改变模型权重。
- worker失败保留no_face等具体类别；超时UNKNOWN、不自动重试；缺模型/规则/权重身份为BLOCKED_PRE_SEND。
- 外部参考Adapter保留官方前向，只调整相对模块导入；HiFi原始距离、Omni Logit/官方二值语义分开，不伪造连续概率或像素GT。

本轮对41个核心符号做独立AST逐项比对一致，另核对记录几何、参考pipeline、Gate和Source规则/质量/调度六个辅助符号一致；HiFi/Omni类因相对导入适配不声称整个类AST逐字相同。全部198项原始候选的SHA/大小/mtime保全，结果见[验证记录](validation_1208.md)。源项目未写入。

## 未迁移资产

业务Real/Fake、业务派生Mask/特征/Norm统计、内部epoch016/业务训练Head、原始Run/逐样本业务记录、秘密/账号、内部域名/IP、镜像层和归档、Project03均不入库。历史淘汰算法/生成器、旧多GPU脚本和Web Demo也不作为默认实现。两套镜像身份及本地恢复证据以私有补充交付，公开仓库只含兼容性方法。

第三方代码与权重/数据各自条款保留。没有统一为所有实现添加MIT/Apache许可。当前真实模型Smoke和5090验证未完成，不通过写示例配置或Fixture伪造READY；缺口不阻止把已授权、已验证的软件部分交接。
