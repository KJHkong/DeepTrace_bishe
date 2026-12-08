# 公开数据获取与划分 · 1208

**先看[训练与评测用途总对照](data_training_and_benchmark_handoff_1208.md)。本页是资源发现指南，不是已冻结训练清单；最终公共Test以[evaluation_benchmark](../evaluation_benchmark/README.md)为准。**

本轮未下载数据正文。精确清单为[public_datasets.json](../configs/public_datasets.json)；个人数据放`/mnt/data/DRSF/datasets/`，不入Git。

FFHQ作者另有不用于开发或改进人脸识别技术的用途说明；须结合本研究用途、逐图原许可与署名要求审查，不能只看到公开下载就推定任意使用。

|数据|公开入口与许可/申请|用途与文件组织|
|---|---|---|
|FFHQ|[NVIDIA作者仓库](https://github.com/NVlabs/ffhq-dataset)。数据集/脚本CC-BY-NC-SA4.0；图片作者与许可逐条保留，部分需署名，不能推定所有图为CC0。|Real攻击素材；`images1024x1024`+JSON，原图与生成血缘分开。官方1024图约89.1GB，按存储预算规划，不因本任务自动全下载。|
|FF++|[作者仓库](https://github.com/ondyari/FaceForensics)，[申请表](https://docs.google.com/forms/d/e/1FAIpQLSdRRR3L5zAv6tQ_CKxmK4W96tAab_pfBu2EKAgQbeDVhmXagg/viewform)。代码MIT，数据独立Terms of Use。|主训练和经典方法评测。原视频/四类操纵视频/官方Split/压缩版本及Mask变换绑定；有Mask不代表当前个人目录已拿到并正确对齐。|
|MMTT|[HF公开分发](https://huggingface.co/datasets/LianJC/MMTT-Dataset)，revision`5cd876de694c3cb196545f1fe5d2ac3a82a85a05`。Card标MIT，但发布账号、原始图像/上游数据权利链仍需确认，不能仅凭标签完成授权审查。|Mask/文本参考；六卷`dataset.tar.gz.part00..05`+`dataset_json.tar.gz`。约46.2GB分发体积，解压及拼接另留空间。页面Streaming预览报错，不等于本地档案损坏。|
|FFTG/VLFFD|[作者仓库](https://github.com/skJack/VLFFD)。本轮未找到根LICENSE，默认不复制其代码/标注进发行仓库。|四类FF++ JSON文本与比较生成工具；还需获准的FF++图像，不是独立于FF++的测试源。差分Mask不是自动独立Gold。|
|Celeb-DF-v2|[作者入口](https://github.com/yuezunli/celeb-deepfakeforensics)，按其表单申请。条款由作者提供，不假设允许镜像分发。|跨数据集测试；`Celeb-real/YouTube-real/Celeb-synthesis/List_of_testing_videos.txt`。保留官方518视频Test名单。|
|DFDC|[Kaggle官方页面](https://www.kaggle.com/c/deepfake-detection-challenge/data)。需个人账号接受数据/竞赛条款；本轮未验证登录或归档权限。|跨数据集测试；保留分卷与视频`metadata.json`，不能随机帧拆分泄漏演员/源视频。|
|DF40|[项目入口](https://github.com/YZY-stack/DF40)。本轮直接文档获取未成功，当前下载/许可需复核，不猜网盘地址。|未见Generator留出；冻结方法清单和上下游Real来源后再抽帧。|

FFHQ在作者代码目录执行：

```bash
python download_ffhq.py --json --images
```

MMTT在个人环境下载（需要已安装HF CLI，预先评估完整卷与解压空间）：

```bash
hf download LianJC/MMTT-Dataset --repo-type dataset --revision 5cd876de694c3cb196545f1fe5d2ac3a82a85a05 --local-dir /mnt/data/DRSF/datasets/mmtt/raw
```

按作者说明显式顺序拼接00–05卷，校验完整性后安全解压；不能随意把每卷当独立tar提取，也不能将未经核验的归档路径直接写到根目录。FF++与Celeb-DF使用个人获得的作者下载脚本/链接；下述Kaggle命令是一般资源获取入口，可能下载整套竞赛资产，并不等于精确取得DFCEB的5000条labeled Test；正式Benchmark优先按其独立指南取得所需部分及对应标签。DFDC在接受规则后可用`kaggle competitions download -c deepfake-detection-challenge -p /mnt/data/DRSF/datasets/dfdc/raw`。本轮未执行这些命令。

每个输入/生成Pair保留image SHA、Source/Target/video/frame/PTS、生成工具与版本、变换链、许可来源和Split。先在原始身份/视频/来源连通组上划分，再生成与抽帧；关联Source与Target不跨集合。多帧、多个Modifier版本和空间/文本派生标注不能被当独立新样本任意拆分。未知身份保持UNKNOWN。

公共训练、Val与最终跨Dataset/Generator Test用途事先固定；归一化、阈值与Checkpoint只用相应Train/Val。公开-only实验和内部历史成绩分别存档，禁止用业务结果补齐公开基准空白。
