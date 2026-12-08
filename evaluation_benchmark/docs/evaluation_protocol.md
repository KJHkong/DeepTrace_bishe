# 固定处理和运行协议

1. 成员：FF++官方test源对展开140源视频与每方法140有向伪造；四方法Deepfakes/Face2Face/FaceSwap/NeuralTextures。CDF只读作者518清单，并交叉检查数字与目录标签。DFD枚举名义来源中的本处理版本3429条，标derived。DFDC严格读取`is_fake`且拒绝未知值。DF40限定FF域，每方法共享140真实参考，计划140假。
2. 存储帧数n，k=min(n,32)；按数值文件stem时间排序，重复时间ID报错。n>32时第i位置`floor(i*(n-1)/(k-1))`，含两端；短序列全用，不复制填充。已有同像素不同时间帧只标记，不按分数重选。
3. Bench不重编码、不二次Haar裁脸；作者预处理脸图进入模型声明的resize/normalize。原视频接口`dfceb.video.decode_selected`仅验证了合成AVI；多人脸/track需另固定协议并验收，不能把本版本称原视频处理完全复现。
4. 有效视频要求所有选定帧获得有限[0,1]p_FAKE；均值为video_score。一帧ERROR/INVALID/UNKNOWN则视频INCOMPLETE，无剩余帧补均值。缺失视频保留计划分母。
5. 模型固定、确定性图像分类器同一SHA可复用分数，包括失败/未知，避免DF40真实参考重复推理。随机或上下文依赖模型应另设计明确版本，不直接套用此缓存语义。
6. 各模型固定同一成员和索引。Run独占新目录，无自动恢复/重发；中断后保留attempts，先人工核对已派发状态，不能换Run无条件重发可能收费的调用。

## 分开带帧的两个清单

`build_local_release.py`保留两个`*_planned.jsonl`原成员计划，`integrity/units.jsonl`保存原审计结果；审计完成后自动生成两个`*_bound.jsonl`供正式Runner使用。后者保持所有计划成员（包括缺失），将已证实内容相同的序列合并重采样group，同时记录原group。`content_equivalence.json`保存逐组证据；不更改GT和发布ID。

另外生成`*_unique_content_available.jsonl`作为**去重且仅有效媒体**的具名敏感性子集，不替换主计划分母。按每库/每DF40方法内部、相同有序RGB形状/像素序列确定性保留最小unit_id；三方法共享REAL仍各自保留。相同选定帧不等于原视频全长一致，报告时写明范围。当前DFD分发发现7对同标签REAL整存储序列重复；原363R保留，唯一内容敏感性为356R。不同标签的相同选定序列会阻断构建，先调查，不自动改标签。

`run_benchmark.py`输出逐帧/视频JSONL与CSV、每帧dispatch记录、run_config、metrics.json、scorecard.csv、summary.md、invalid_predictions.csv及receipt。保存权重/配置/代码/Manifest/协议身份。YAML配置使用JSON兼容子集，解析器不接收任意YAML语法。

FF++按源对组bootstrap；其他无绑定身份时只按video组，不能据此证明身份独立。相同源/视频已知跨模型Train/Test时先处理泄漏；完全不同SHA不能排除同人/同源。

协议参考[Effort实验部分](https://arxiv.org/html/2411.15633v3#S4.SS1)，但这里的确定性时间抽样、严格失败规则不声称逐行复现其不同配置/loader。论文数值只能在相同成员、预处理、聚合下直接比较。

补充内容交叉：DF40 BlendFace与SimSwap的`880_135`在本次选定帧上内容相同，标签均为FAKE。保留两个方法的发布成员并使用原FF++配对来源组，不当作两个独立来源；这不证明两个Generator整体等价。
