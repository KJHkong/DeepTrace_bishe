# 普通Detector与Intern-Decision Adapter恢复 · 1209

两类模型使用同一Runner、成员/帧SHA、严格视频聚合和指标。此包提供通用接口，不附带公司模型实现、权重、业务清单或日志。模型权重须本人按条款取得；示例配置不代表路径或模型已存在。

## 普通视觉分类器

- `torchscript`支持真实导出二分类模型，输入尺寸/mean/std及`p_fake`或`two_logits`必须按原模型声明。
- `native_detector`通过可信`module:factory`加载原生外部实现。对象实现`score_raw(path)`，返回原始两类`logits`、可选原生`p_fake`及真实`preprocessing`；配置显式类顺序，通常REAL/FAKE。绑定Checkpoint SHA、配置和后端身份。
- 若同时返回原生p_FAKE，须与映射后的logits一致；不一致立即错误。无法取得连续分数时不能用语言confidence或随意常数补AUC/AP。
- 输入保持模型原生脸检测/对齐/归一化；不能把通用resize改名成原模型预处理，也不以随机模型替代加载失败的真实模型。

## Intern-Decision 2B / 4B

[官方2B说明](https://huggingface.co/internlm/Intern-Decision-2B)、[4B](https://huggingface.co/internlm/Intern-Decision-4B)、[官方仓库](https://github.com/InternLM/Intern-Decision)。先取得原生Base、Tokenizer/Processor和完整分片，固定SHA与源码版本。

`intern_decision`加载显式SHA绑定的官方`src/inference/hf_backend.py`及原compiler。保持Checkpoint chat template、空thinking块和完整assistant skeleton；不调用自然语言generate。不向请求传GT或targets。

1. 全局真实性field由配置显式命名，REAL/FAKE选项顺序保留。
2. 找到`<decision>`，从其前一位置提取候选符号A/B（按实际Tokenizer映射）的原始logits。
3. 仅对两个候选做softmax，映射FAKE为p_FAKE，保存候选Token ID、决策位置、logits、Processor网格和输入token数。
4. 温度显式记录。当前真实Smoke采用T=1原生候选分数，不按测试拟合；官方模型各自默认校准温度是另一种配置，不能混称本任务领域的校准后概率。该分数是候选条件概率，不保证DeepFake任务概率校准。
5. 可选`lora_path`使用PEFT，配置/权重均绑定，加载键必须完整匹配。当前Base实际Smoke不等于任何LoRA权重已经通过；实际LoRA仍需自己的RF最小Smoke。
6. Region-Decision需模型定义的独立全局field和原生全局logits，不能平均区域概率。本Adapter不自动复现任意改进结构或联合区域模板；结构变化通过新插件明确适配。

模板：`configs/intern_decision.example.json`、`intern_decision_4b.example.json`、`native_detector.example.json`。示例短Prompt只说明接口；真实Run应绑定实际使用全文/SHA，不能与旧Prompt成绩混称。当前运行仍需按实际训练暴露填表。

## 环境隔离和故障

统计库与模型环境可以独立。`subprocess`启动常驻单模型worker，stdout为JSONL、stderr为本地日志；READY后才派发图片。跨边界仅传图像路径、SHA与帧ID，不传GT。超时保留UNKNOWN_OUTCOME并关闭该worker，不自动重发；软件故障需记录修复条件和新Run，不能覆写旧失败。

```bash
python scripts/model_worker.py --config configs/classifier.local.json
```

实际通常由`configs/subprocess.example.json`通过Runner启动，不另开并发模型。模型环境需安装匹配的Torch/Transformers/PEFT与本地编译工具。某些权重附带脚本有Python3.12语法，3.11环境可选择已核实的官方仓库HFBackend，而不是改写原权重文件。

CUDA/Triton/驱动/ptxas必须匹配；有GPU并不等于能执行内核。旧驱动可能需要指定其兼容工具链；**个人RTX5090应使用适配Blackwell的新CUDA/Torch栈，不能机械复制旧CUDA11.8方案**。先做非敏感几何门禁，再做真实RF。源码、Base、LoRA、预处理或工具链变化均作新配置记录。

目标5090本轮未实机验收。公开模型下载和大依赖安装由本人按独立环境执行，不拿内部权重冒充作者公开权重。
