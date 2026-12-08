# BASS · Paired Spatial Supervision

日期：2026-12-08。已按授权移植最终数值核心和配置化CLI，业务Map/原校准数值不迁移；公开-only数据必须重新分组与拟合。真实外部模型与5090验证待完成。

## Motivation / Related Work

配对图提供“发生了什么变化”的可追溯线索，但像素变化还包含压缩、颜色和配准误差。以DFFD式RGB配对差异为基础参照，依次引入结构、频域、模型响应与语义条件候选，并用统一评价比较增量、冗余和失败模式。当前RGB公式是本工程固定实现，不宣称与DFFD作者代码逐像素等价。[DFFD论文](https://openaccess.thecvf.com/content_CVPR_2020/html/Dang_On_the_Detection_of_Digital_Face_Manipulation_CVPR_2020_paper.html)、[FF++](https://github.com/ondyari/FaceForensics)、[VLFFD](https://github.com/skJack/VLFFD)可作监督构建参考，许可和GT语义单独检查。

## Algorithms

|通道|实际来源、定义与输出|
|---|---|
|rgb|`RGB2GRAY(abs(float32 After−Before))/255`，配对灰度强度差|
|ssim|固定Gaussian SSIM、窗口11，RGB通道平均后`clip(1−SSIM,0,1)`|
|df2|After-only DefakerOne2 Preview连续定位；原生双类Logit先恢复After尺寸再softmax；Native Binary另存|
|H1|Raw域`.5×SSIM+.5×DF2`|
|H3|Raw域`min(SSIM,DF2)`|
|dct|8×8块AC-DCT，低/中/高频分别`u+v=1..3/4..7/8..14`，各带Δ系数L2/8后等权合成；右下REFLECT101填充并恢复块足迹|
|wavelet_sub2|Haar两级三方向差异，`abs(Δcoef)/2^j`，方向/级别等权，固定边界填充与足迹恢复|
|ssim_boundary|Raw SSIM×BiSeNet19软Face灰度膨胀；半径随检测框按固定规则计算；不是纯环带|
|dct_face|Raw DCT×BiSeNet19软Face概率和|

九通道=五个Forensic根响应+四个派生通道，不是九份独立证据。Missing DF2同时影响H1/H3；Missing ROI影响后两项。缺失保存N/A和dependency reason，不能用零数组充作有效空Mask。软响应不是校准概率；DF2教师、Parsing先验也不是GT。

## Validation Strategy

冻结V1.2的D1/D2正式外部参考只有HiFi-Net与OmniFD，DF2不为自身及其融合评分。固定Top5%/10%有效面积，稳定排序的tie规则，不逐图Min-Max；每图/各预算/可用模型聚合口径保持预先定义。

|维度|回答的问题|主要定义与边界|
|---|---|---|
|D1 EAS|空间高响应排序是否与独立参考相近？|`100×[.5×TopK-IoU+.5×(Spearman+1)/2]`；常量参考不伪造有效排名|
|D2 SCS|相对RGB的新增区域是否有外部支持？|Novelty=`新增/Candidate TopK`；对可用模型先平均Support，再`100×sqrt(Novelty×mean Support)`|
|PPS|新增区域是否得到官方二值阳性支持？|分别保留HiFi/Omni/joint；它是诊断而非伪造真值|
|D3 EDS|候选是否带来不同的空间信息？|在有效响应并集内`100×(1−abs(Spearman))`，排除共同零背景；高多样性也可能来自噪声|
|D4 RBS|是否与真实公开空间参考一致？|当前正式成绩N/A；没有可信像素GT时不拿DF2、Fixture或生成Alpha冒充|

不同Generator、Identity/Natural Control、前景面积、模型耗时与失败率和固定色阶Gallery共同使用，不为凑更高代理分逐图调参。早期H2/H4、其他差分/融合探索保留为历史证据，不混入最终九通道默认Pipeline。

## Pipeline / Input / Output

```mermaid
flowchart TD
 I[Before+After / SHA / 来源与记录几何] --> G[只重放已记录Resize/Crop/Pad]
 G --> V[共同有效域V]
 G --> D[RGB / SSIM / DCT / Wavelet]
 G --> F[After-only DF2]
 G --> P[After-only脸检测与BiSeNet]
 D --> R[原生After坐标Raw通道]
 F --> R
 P --> R
 R --> H[Raw H1/H3与ROI派生]
 H --> N[按通道Train-only正响应P95固定Norm]
 N --> T[Image / Map×V / V共同Letterbox224]
 T --> A[valid-aware 16x16 Patch Target]
 A --> O[Manifest / 可用性 / DAG / SHA / Gallery / 下游Adapter]
```

Swapping Before=Target，Editing Before=Source。FF++按经过核对的源目标命名及同帧/PTS关联取原视频，不能只因尺寸相同就当像素已配对。未知几何拒绝或标记，不用估计配准/光流把真实编辑抵消。

Raw为float32原生After坐标；融合先在Raw域完成，再逐通道Norm，不能把归一化父图融合当同一个结果。默认Norm `sat_pooled` 为`M/(M+s+1e-12)`，`s`仅用Train有效区正响应拟合P95；不使用Val/Test重新估计。

共同变换保持`resize(M×V)/resize(V)`；Patch目标为`mean(M×V)/(mean(V)+eps)`，权重为`mean(V)`。16×16适配224输入/CLIP14；32×32是面积汇聚对照，不是CLIP原生Token网格。零覆盖权重0，缺失通道availability=false。

移植CLI分离`raw_run/{raw,records,raw_manifest.jsonl}`、`targets/{patch_targets,dataset_manifest.jsonl,normalization.json}`及独立Gallery/Evaluation目录；Meta记录原图/响应/模型/参数/几何SHA、DAG与失败。按磁盘策略保留原生或精确Patch；当前内部10K完整九通道存档是16×16，不把显示放大图称为原生Mask。

## Downstream Usage / 如何重建

先用公开配对验证RGB/SSIM及变换，再补DF2和ROI；新数据Split确定后重新拟合Norm并保存配置SHA。Adapter提供`after_image224`、各通道Raw/Norm/Patch、`valid_patch_coverage`、`channel_available`和来源绑定。训练张量的缺失占位仅为计算槽，必须乘availability×coverage，不改变档案缺失语义。

已提供`python scripts/bass.py {generate,fit-targets,evaluate,gallery}`。模型绑定、导出命令及九通道缺失语义见[Adapter指南](../../docs/algorithm_adapter_guide_1208.md)，恢复步骤见[HANDOFF](../../HANDOFF.md)。合成CPU九通道通过，真实权重/5090仍待验。

## Limitations

差分可响应全局光照、背景和编码；频域有JPEG块边界；DF2可能响应非目标人脸或Logo；ROI带人脸先验且可能漏掉脸外变化。外部模型训练数据与FF++可能重叠，外部一致性不是独立泛化认证。Norm增强低响应也可能放大自然扰动；Identity/Natural、真实GT与未知攻击验证不可省略。
