# 模型恢复与实际可用性

Benchmark不附带任何分类器权重。使用本人有权使用的DeepTrace/分类器导出TorchScript，或为公开作者模型实现`module:factory`插件。训练预处理、分数语义、模型commit、checkpoint SHA、Train/Val/Test与Teacher暴露应保存；固定0.5只适用于声明为连续FAKE分数的模型。

公开基线入口：[DeepfakeBench作者模型发布](https://github.com/SCLBD/DeepfakeBench/releases/tag/v1.0.1)、[作者推理说明](https://github.com/SCLBD/DeepfakeBench)。需选择对应Detector完整权重与官方模型代码，不能把ImageNet backbone当已训练DeepFake分类器，也不把通用CLIP当Detector。下载由用户按发布条款独立完成；本轮没有验证这些权重在5090加载。

[Effort作者仓库](https://github.com/YZY-stack/Effort-AIGI-Detection)由其论文给出，但当前精确Checkpoint下载及许可未完成重新核验，暂不提供猜测的下载命令。Bench具备通用模型接入边界；**作者模型专用Adapter、权重加载和GPU实机验证仍需后续完成**，不称“一键复现所有模型”。

TorchScript示例`configs/torchscript.example.json`的尺寸/mean/std/output/fake_index只是需要按真实模型改写的接口配置，路径不存在。不要直接使用示例参数来改变作者原模型预处理。实际模型Run需独立版本和Smoke；模型加载不成功时停止，不生成随机替代分数。
