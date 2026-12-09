# Classification Adapter合同

统一`score(path,frame)`返回有限连续FAKE score、真实preprocessing和JSON metadata，不接收GT。支持TorchScript、native_detector、intern_decision、可信plugin和subprocess隔离。模型权重/原生预处理/类别映射必须显式绑定，缺模型不填随机分数。

Native桥接要求真实两类logits与显式方向；若有原生p_FAKE则验证一致。Intern读取显式全局决策field、<decision>前一位置候选Token logits，不平均区域概率；可选LoRA完整键严格匹配。常驻JSONL模型worker在READY后串行派发，超时保留UNKNOWN且不重发。私有模型源码/L4数据不在本包。细节见`../docs/model_adapter_recovery.md`。
