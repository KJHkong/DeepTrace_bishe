# DeepTrace · 毕业论文研究工程

**Robustness Evaluation of Deepfake Detectors against Unseen Forgery Attacks**

研究链路：可控伪造生成 → BASS多来源空间弱监督 → 冻结视觉特征定位学习 → 未见攻击与跨数据集评测。

本仓库于2026-12-08按用户确认的公司许可，迁移Project01、BASS与DeepTrace的精选代码/配置/技术文档。没有打包业务图片、派生Map/特征、内部Checkpoint、服务镜像、凭据、旧Run或Project03。第三方模型和数据从作者渠道按各自条款获取。

- [HANDOFF：恢复步骤、命令和边界](HANDOFF.md)
- [Project01：Swapping / LivePortrait / Modifier / Gate](project1_deepfake_attacker/README.md)
- [BASS：九通道、评价与Patch目标](project2_deeptrace/bass/README.md)
- [DeepTrace：单/多头、损失和Benchmark](project2_deeptrace/detector/README.md)
- [训练数据与评测用途总对照](docs/data_training_and_benchmark_handoff_1208.md) · [公共分类Benchmark](evaluation_benchmark/README.md)
- [公开模型](docs/model_weights_guide.md) · [公开数据](docs/dataset_guide.md) · [环境](docs/environment_guide.md)
- [两套团队服务的5090兼容性](docs/container_services_5090_1208.md)
- [源文件迁移与验证清单](docs/migration_manifest.md)

**验证范围：**已移植数值核心、配置化串行入口、SHA/坐标与缺失通道控制；合成配对九通道→Norm/Patch→Gallery/参考评价、合成缓存定位头CPU训练均实际通过。公开权重真实推理、5090运行及分类检测器加载尚未验证。代码流程通过不代表定位准确率或鲁棒性已证明。

```bash
python scripts/check_environment.py
python scripts/smoke_test.py --level packaging
python scripts/bass.py --help
```

首次在个人机先恢复最小公开样本，按HANDOFF补模型Smoke；不要把历史业务成绩当个人公开数据复现结果。
