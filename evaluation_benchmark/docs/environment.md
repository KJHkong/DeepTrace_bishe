# AutoDL / RTX5090 环境恢复

建议Python3.10–3.12新建独立venv，先装`requirements.txt`中的CPU评测库。模型依赖保持单独环境，不搬迁旧CUDA环境。若只统计已保存分数可不装CUDA。

一个明确的Linux安装候选（并非最新版本承诺）：

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python scripts/check_environment.py
python -B -m unittest discover -s tests -v
```

来源：[PyTorch官方历史版本2.8安装表](https://pytorch.org/get-started/previous-versions/#v280)。RTX5090需合适宿主驱动与Blackwell兼容构建；旧Torch包可import不证明其GPU内核/自定义算子可用。仅在确认自己空闲单卡后显式测试：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/check_environment.py --gpu
```

GPU适配器配置用`cuda:0`（指可见的那张卡）；默认CPU。`check_environment`默认不执行GPU内核。新机器还必须用实际模型、权重和一个自有公开测试样本Smoke后才能跑正式评测。本次没有在目标RTX5090安装、下载权重或测试内核。

OpenCV负责可选视频解码。`ffmpeg`/`ffprobe`命令是否存在和OpenCV内置FFmpeg是不同检查项；作者原视频预处理若要求CLI，需另安装并记录版本。合成MJPG读写测试仅验证接口，不代表所有公开编码均已验收。

CPU固定帧协议/指标/路径门禁、TorchScript边界、故障保留有离线测试。版本锁文件是目标安装规格，不能称为已安装的5090环境快照。
