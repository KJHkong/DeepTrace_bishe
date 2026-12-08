# 迁移验证记录 · 2026-12-08

## 已实际通过

- 科学/训练/准备测试23项、Attacker测试7项，合计**30项通过，0失败**。仅CPU、临时合成配对/特征和明确标记的离线Mock；没有真实模型性能结果。
- 科学组实际执行：

```bash
PYTHONPATH=tests CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m unittest test_bass_numeric test_bass_pipeline test_detector_port \
  test_training_runner test_portable_completion test_delivery_invariants test_preparation -v
```

迁移机使用已有Python3.10科学环境（Torch1.12/cu113包，但CUDA禁用；NumPy1.24/SciPy1.9/OpenCV4.10/Pillow9.5）。Attacker组使用已有Python3.11/Pydantic2.10.4环境，执行：

```bash
PYTHONPATH=tests CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -m unittest test_attacker_port -v
```

原始日志在本机独立迁移审计目录`logs/{final_science_suite,final_attacker_suite}.log`，不提交含本机路径的原始日志。个人目标核心依赖齐全后可一次执行`python -B -m unittest discover -s tests -v`。测试未安装新依赖，没有GPU任务。

- 临时真实PNG配对文件→九通道（DF2/ROI输入为明确合成Fixture）→Train-only Norm/Patch→D1/D2/D3/PPS→Gallery完成；不是外部模型推理。缺通道N/A、防覆盖、跨Split和After绑定漂移均覆盖。
- 合成CLIP形状缓存的定位头实际CPU优化一步，保存/严格重载Checkpoint，Val选择与Test/零/Train均值指标完成。不是公共CLIP模型Smoke。
- 独立公式验收验证D1同序/反序、D2先平均支持再开方、D3绝对Spearman；变异测试允许零Loss预算后测试如期失败，源文件字节恢复一致。
- 41个选中核心符号AST一致；六个额外辅助符号AST一致；原198项候选SHA/大小/mtime均不变。来源改动和独立新wrapper分开记录。
- 包装JSON/Python AST/准备模块导入检查通过；API CLI帮助命令、模型下载计划只作离线检查。所有拟发布文件进行敏感模式、私有路径/地址、权重/业务文件、符号链接和大文件检查。

## 已实现但未作真实模型验证

三种换脸/LivePortrait worker、完整DF2/Parsing/HiFi/Omni公开权重加载、公共CLIP特征缓存、个人机定位训练和分类Detector推理。当前平台没有RTX5090且未请求任何GPU，目标Python3.12/Torch2.8cu128也未安装。

内部NISP原镜像和业务Detector旧运行时的5090兼容性均TARGET_NOT_VERIFIED。NISP的CPU兼容路径有历史真实验证，本轮未启动。BatchMode只读SSH认证未成功，本轮不声称重新inspect镜像或当前服务健康。

## 明确未执行

大权重/数据下载、镜像pull/save/load/start/restart、RPC、API图片上传、GPU推理/训练、DINOv3融合、Backbone解冻、联合分类定位、业务数据复制。正式D4成绩N/A；没有以Mock/Fixture填正式性能表。

`python scripts/smoke_test.py --level pipeline`返回状态REQUIRES_REAL_WEIGHT_AND_DATA_SMOKE并退出3；这是显式的真实验证待办状态，不能因包装通过将其改写为模型恢复完成。
