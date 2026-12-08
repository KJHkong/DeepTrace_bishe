# BASS 输入/输出与模型适配契约 · 1208

数值核心保持原实现；个人移植新增的是配置/文件边界，不是新差分算法。所有命令从仓库根目录运行，输出为新目录，已有目录不覆盖。

## 配对 Manifest

JSON数组或JSONL，每行至少：

```json
{"sample_id":"public_0001","group_id":"source_component_0001","split":"train","generator":"inswapper","operation":"identity_swap","before_path":"/mnt/data/DRSF/data/target.png","after_path":"/mnt/data/DRSF/data/fake.png","before_sha256":"REPLACE_WITH_64_HEX","after_sha256":"REPLACE_WITH_64_HEX"}
```

SHA必须实际计算，不使用上面占位字面量。换脸Before=Target，Editing Before=Source。已知source/target/identity/video连接应先归入同组；程序检查group及任一Before/After SHA不可跨Split，**不自动证明身份/视频独立**。原始同画布处理不是自动配准。已知Resize/CropPad必须由`geometry_context`引用真实逐阶段input/output SHA及算子参数；来源示例为Attacker输出`pairs.jsonl`。未知变化不能猜几何。

加载RGB采用EXIF转正坐标。外部Map也必须在**转正后的原始After栅格**，必须先验证EXIF及坐标；尺寸相同不能排除翻转/方向错位。含非平凡EXIF方向的输入建议先建立显式转正派生版本并记录原图/派生SHA，不能给外部OpenCV栅格与Pillow转正栅格不同的图硬拼。

## DF2

在独立DF2环境中，从作者固定Preview资产恢复`<assets>/preview/{seg_head.pth,vit_head/,...}`；定位源码`segmentation_infer.py`固定SHA见模型指南。CLI以GPU UUID显式选择：

```bash
python scripts/df2_worker.py --gpu GPU-YOUR-UUID --assets /mnt/data/DRSF/weights/df2_localization \
  --official-source /mnt/data/DRSF/external/DefakerOne2/segmentation_infer.py \
  --output /mnt/data/DRSF/outputs/df2_cache_01
```

等待stdout单行READY，再向其stdin逐行发送`{"image":"<真实After路径>","sha":"<真实SHA>"}`，一次一个；完成发送`{"stop":true}`。错误不自动重试；缓存重复拒绝覆盖。官方ViT/DINO/视觉头真实加载和5090推理尚未在本轮执行。

```bash
python scripts/export_df2_artifacts.py --pairs /mnt/data/DRSF/pairs.jsonl \
  --cache /mnt/data/DRSF/outputs/df2_cache_01 --output /mnt/data/DRSF/df2_artifacts.jsonl
```

适配记录必须带：`after_sha256,coordinate_space=after_original_raster,model_version=DefakerOne2_Preview,semantics=continuous_probability,checkpoint_sha256,map={path,sha256,bytes}`。Map float32、原生H×W、finite [0,1]；本方法概率来自双类Logit恢复后softmax，不逐图Min-Max。原生Binary另存，不能伪造成连续输出。

## CPU ROI

```bash
CUDA_VISIBLE_DEVICES='' python scripts/roi_worker.py --pairs /mnt/data/DRSF/pairs.jsonl \
  --simswap-repo /mnt/data/DRSF/external/SimSwap \
  --parser /mnt/data/DRSF/weights/bisenet19/79999_iter.pth \
  --resnet18 /mnt/data/DRSF/weights/bisenet19/resnet18-5c106cde.pth \
  --haar /mnt/data/DRSF/weights/haarcascade_frontalface_default.xml \
  --hog-fallback --output /mnt/data/DRSF/outputs/roi_01
```

唯一Haar或HOG人脸→固定1.35×扩框→BiSeNet19→原生概率恢复。CPU自动框不是人工终审。失败单独记`unavailable.jsonl`，不猜框。`roi_artifacts.jsonl`包含After SHA、BiSeNet19、checkpoint SHA、坐标、face/boundary绑定；Boundary是Face软灰度膨胀，非纯轮廓环带。

原图方向、Haar资源、DLIB fallback与外部模型代码必须验证；`--hog-fallback`只用HOG，不需要DLIB68形状预测器。BlendFace所需DLIB68属于另一功能。

## 九通道生成 / Norm / Gallery

```bash
python scripts/bass.py generate --pairs /mnt/data/DRSF/pairs.jsonl \
  --df2-artifacts /mnt/data/DRSF/df2_artifacts.jsonl \
  --roi-artifacts /mnt/data/DRSF/outputs/roi_01/roi_artifacts.jsonl \
  --output /mnt/data/DRSF/outputs/raw_01
python scripts/bass.py fit-targets --raw-run /mnt/data/DRSF/outputs/raw_01 --output /mnt/data/DRSF/outputs/targets_01
python scripts/bass.py gallery --raw-run /mnt/data/DRSF/outputs/raw_01 --output /mnt/data/DRSF/outputs/gallery_01
```

Raw NPZ保留原生`after,valid`和实际存在通道；Manifest明确missing reason和父模型provenance。目标NPZ保留`after_image224,raw__<c>,sat_pooled__<c>,valid_patch_coverage,channel_available,raw_channel_available`；Norm不可用时不写相应key。至少5个Train正响应样本、256有效正像素才能拟合P95。Raw可用与Norm校准可用是两种状态。Patch为16×16；放大预览不产生额外原生细节。

Gallery为固定[0,1]Raw叠加图，原始Before/After并列，缺通道N/A。使用个人实例HTTP服务器并转发端口查看，不将本地绝对路径当远端浏览器URL。

## 独立参考模型

每个外部模型分别执行，不能强混旧MMCV/Torch环境。资产根结构按原适配器固定：`external/HiFi_IFDL`、`external/OmniFD`、`models/hifinet_hifi_ifdl/{HRNet,NLCDetection}/750001.pth`、`external/HiFi_IFDL/center/radius_center.pth`、`models/omnifd/omnifd_swin-s_50k_forgerynet.pth`。这些模型真实5090加载待验证。

```bash
python scripts/reference_worker.py --model hifinet --assets-root /mnt/data/DRSF/reference_assets \
  --pairs /mnt/data/DRSF/pairs.jsonl --device cpu --output /mnt/data/DRSF/outputs/hifi_01
python scripts/reference_worker.py --model omnifd --assets-root /mnt/data/DRSF/reference_assets \
  --pairs /mnt/data/DRSF/pairs.jsonl --device cpu --output /mnt/data/DRSF/outputs/omni_01
python scripts/merge_reference_artifacts.py --inputs /mnt/data/DRSF/outputs/hifi_01/reference_artifacts.jsonl \
  /mnt/data/DRSF/outputs/omni_01/reference_artifacts.jsonl --output /mnt/data/DRSF/references.jsonl
python scripts/bass.py evaluate --raw-run /mnt/data/DRSF/outputs/raw_01 \
  --references /mnt/data/DRSF/references.jsonl --output /mnt/data/DRSF/outputs/eval_01
```

HiFi保存原始距离排序及官方阈值2.3阳性；Omni保存原始logit排序及作者阳性，不用sigmoid概率0.5擅自替换其官方阈值。HiFi恢复连续距离采用bilinear、官方native二值采用nearest；Omni沿官方postprocess恢复原图。D1固定Top5/10%，D2相对RGB新增区域，PPS单独诊断，D3排除共同零背景。DF2禁止放进参考模型集合，D4 N/A。输出逐样本JSONL、含defined N的Scorecard及Generator分组；不是像素定位真值成绩。

## 接入新算法

新增纯函数或外部模型artifact adapter，声明父响应依赖、语义、固定映射/阈值、输入/权重/参数SHA、After坐标、有效域与失败状态；在`pipeline.CHANNELS`及生成路由显式注册新版本，并加数值/坐标/缺失性测试。不能只改配置就声称未知算法已实现，也不根据Test或逐图代理分调权。新通道不覆盖冻结九通道基线。
