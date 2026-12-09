# DFCEB V1.1 四层分类协议 · 1209

原DFCEB-v1.0-processed32清单不覆盖。V1.1在同一处理定义下分为四层，配置见`protocols/v1_1/`；数据冻结状态以本轮最终收据为准，配置文件存在不代表实测已通过。

|层|范围|计划与当前媒体|
|---|---|---|
|L1 同域|FF++ c23 Official Test，4方法|140R/560F，700|
|L2 跨库|CDF-v2、Google DFD derived、DFDC labeled Test|518＋3429＋5000计划；8651可用，DFDC缺296；DFD相对名义发布仍缺2F|
|L3 跨方法|DF40 FF域八方法|每方法共享140R＋140F计划；InSwapper118F、e4s115F，其余140F；2240逻辑成员/2193可用|
|L4 业务/攻击|明确授权的本机私有清单|不发布私有成员、路径、模型实现或运行日志；不混公共论文Macro|

八方法是BlendFace、InSwapper、SimSwap、UniFace、MobileSwap、e4s、FaceDancer、FSGAN。FaceDan/InSwap/MobSwap等保留别名。新增五方法的REAL索引逐一验证等于官方FF++140Test；MobileSwap索引Test中的718条非目标配对明确排除；e4s缺25索引ID单列，不从其他视频补齐。

## 相同输入与失败

- 原作者预处理人脸帧，按数值时间ID排序。n≤32全用，n>32选`floor(i*(n−1)/(k−1))`含端点；不补帧、不因分数/脸框优劣重抽。原视频、原face track与完整多人脸裁剪链未全部复现，不能称严格复现Effort所有前处理。
- 模型间固定同一视频/帧清单与原始字节SHA；各模型只保留自己原生预处理。新媒体从完整归档序列确定最多32帧，旧4帧稀疏子集不冒称短序列。
- 每帧连续p_FAKE，视频为全部已选有效帧算术均值。一帧失败则视频INCOMPLETE，无剩余均值补齐。缺失/未验证索引槽位无图片不送模型，但保留计划分母。
- SHA每次派发前校验，保存attempt与真实结果；不把ERROR/INVALID/UNKNOWN改成REAL，不自动重发。确定性单图模型共享SHA可缓存预测及失败；新Run不可绕过未知请求记录。
- 静态图以单帧单位记录，L4的业务类别和生成攻击来源分开；图片与视频不拼池当同一统计单位。

## 统计与模型暴露

各库、各方法独立报告，L1控制不混入跨库平均。Cross-Method等权Macro：`sum(method AUC)/N_methods`；不按帧数/样本数加权，不池化重复REAL。固定八方法之一没有定义AUC时完整八方法Macro为N/A，可另列具名available-method Macro及其方法名单。

默认2000次source/video-group bootstrap；同一次重采样对全部方法共用相同来源组抽样，使共享REAL一起出现。FF++140源视频属于70官方配对来源组；无完整身份闭包时不能声称身份独立。95%区间的有效重采样N与未定义分母必须保留。

固定0.5或独立Calibration阈值；禁止Test最佳F1选阈值。模型/Teacher用过某方法就不能称对应切片是该任务分支的未见方法；数据协议冻结不替模型认证无泄漏。

## 可执行入口

旧三方法Builder默认保持兼容。新八方法需取得作者分发索引并填写`configs/v1_1/df40_eight_registry.example.json`，本机根路径另存私有配置。

```bash
python scripts/build_extended_release.py --roots configs/paths.local.json --registry configs/df40_registry.local.json --output manifests/releases/new_candidate --workers 1
python scripts/run_benchmark.py --manifest manifests/releases/new_candidate/L1_bound.jsonl --roots configs/paths.local.json --adapter configs/classifier.local.json --layer L1 --output predictions/model_L1
python scripts/run_benchmark.py --manifest manifests/releases/new_candidate/L3_bound.jsonl --roots configs/paths.local.json --adapter configs/classifier.local.json --layer L3 --expected-methods BlendFace InSwapper SimSwap UniFace MobileSwap e4s FaceDancer FSGAN --output predictions/model_L3
```

L2同理，L4仅显式私有清单。层错误在模型加载前拒绝；默认串行、独占新输出、不自动重试。JSON兼容YAML配置需要与清单/代码绑定。构建器只产候选；完整数据/协议/真实模型Smoke及保全验收后才冻结。
