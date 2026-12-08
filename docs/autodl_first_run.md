# AutoDL 首次恢复检查 · 1208

完整逐步命令见[HANDOFF](../HANDOFF.md)。精选源码已迁移、发布授权已确认；个人GPU真实恢复尚未完成。

1. 克隆仓库，检查Git commit、NOTICE和MIGRATION_STATE。数据盘单独设置，禁止把公司资产目录整体同步。
2. 新Python3.12核心环境，先运行安装计划，再显式安装cu128核心栈；`check_environment.py`默认不触CUDA，`--gpu`才真实执行小核。
3. 按官方链接取CLIP及所需生成器权重，记录revision/SHA/组件许可。每个旧生成器单独env；DF2及HiFi/Omni不能强装同一环境。
4. 少量合法公开图建立源连通分组→Train/Val/Test固定→生成Smoke→BASS四根→DF2/ROI补9→Train-only Norm/Patch→CLIP缓存→单头CPU/单GPU→五/九头。
5. 逐项检查真实成功/失败、坐标/输入SHA/权重、N/A与负对照。缺模型不补零，不将CPU Fixture算模型结果。
6. 保存实际环境lock、显存/耗时/分数回归，再扩大公开实验；不把DINOv3和联合训练写为已实现。

`scripts/smoke_test.py --level pipeline`返回3表示代码接口已在但仍需真实模型Smoke；返回2才是状态未就绪。包装校验成功不等于模型加载成功。
