# 指标和阈值

FAKE正类，score越大越假。主统计单位video/作者序列；图像/静态图不与video混池。

- TP=Fake→Fake，TN=Real→Real，FP=Real→Fake，FN=Fake→Real。阈值比较`score>=tau`，默认tau0.5仅对声明为[0,1]fake分数的模型。
- Fake Recall=TP/(TP+FN)，Real FPR=FP/(FP+TN)，Precision=TP/(TP+FP)，BA=(Recall+1−FPR)/2，Fake F1=2TP/(2TP+FP+FN)。缺分母N/A。
- ROC-AUC与AP使用真实连续分数，单类集合二者N/A。不得将模型文字confidence冒充p_FAKE，不能用裸预测label制造连续分数。AP是average precision，不是PR曲线梯形面积；受类别比例影响。
- Coverage=有效严格视频/完整计划视频。AUC/AP/BA等基于有效结果，必须一起展示Coverage/REAL与FAKE有效N/失败类别，不能只挑成功子集。
- `ROC_TPR_at_FPR`：测试ROC上FPR≤目标的最大TPR，不插值；这是曲线诊断点，**不是从Test得到可部署阈值**。该字段明确标TEST_ROC_DIAGNOSTIC。极低FPR受REAL样本数量分辨率限制。
- 部署型结果：在独立Calibration REAL确定每模型tau，保守处理分数并列；保存名单/SHA且检查unit/group与Test交叉，再将tau不变地用于Test，报告真实Test FPR及TPR。不得按Test最佳F1调阈值。校准经验FPR小不构成人群低FPR保证，模型/预处理/Checkpoint改变需独立校准。
- 95%区间：按预先固定group（FF++源对组、其他已知源/视频/身份组）有放回采样，默认2000次percentile。原视频ID未知的序列不能虚称身份独立；只有一个类别的重采样不参与AUC/AP分位并报告有效重采样N。不是把32帧作为32独立样本。
- 跨库每库单独报告，固定声明库集合后非加权Macro；FF++控制不混入Effort跨库7库均值。DF40另报每方法，REAL复用不是额外独立视频，不把方法切片拼成大池扩大N。

源码调用sklearn的[ROC-AUC/AP定义](https://scikit-learn.org/stable/modules/model_evaluation.html)，测试以可手算混淆矩阵、AUC和并列阈值验证。这里没有将任何离线Fixture或Smoke样本输出作为正式模型成绩。
