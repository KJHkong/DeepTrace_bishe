"""FAKE-positive metrics. Test ROC points are diagnostics, not calibrated thresholds.
AP/ROC implementations: https://scikit-learn.org/1.1/modules/model_evaluation.html
"""
import math
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve

def ratio(a,b):return float(a/b) if b else None

def classification_metrics(labels,scores,planned,threshold=.5):
 if type(planned) is not int or planned<1 or planned<len(labels) or len(labels)!=len(scores):raise ValueError('Explicit planned denominator required')
 if not isinstance(threshold,(int,float)) or not math.isfinite(threshold):raise ValueError('Finite predeclared threshold required')
 good=[]
 for label,score in zip(labels,scores):
  if label not in ['REAL','FAKE']:raise ValueError('Unknown GT')
  if score is None:continue
  if isinstance(score,(bool,str)) or not np.isfinite(score) or not 0<=score<=1:raise ValueError('Invalid continuous FAKE score')
  good.append((label=='FAKE',float(score)))
 y=np.array([v[0] for v in good],bool);s=np.array([v[1] for v in good],float);p=s>=threshold
 tp=int((y&p).sum());tn=int((~y&~p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum());both=len(set(y))==2
 recall=ratio(tp,tp+fn);fpr=ratio(fp,fp+tn);n=len(y)
 class_counts={label:dict(planned=sum(x==label for x in labels),valid=sum(x==label and score is not None for x,score in zip(labels,scores)),failed=sum(x==label and score is None for x,score in zip(labels,scores))) for label in ['REAL','FAKE']}
 return dict(class_counts=class_counts,planned=planned,valid=n,failed_or_missing=planned-n,coverage=n/planned,TP=tp,TN=tn,FP=fp,FN=fn,
  roc_auc=float(roc_auc_score(y,s)) if both else None,ap=float(average_precision_score(y,s)) if both else None,
  accuracy=ratio(tp+tn,n),balanced_accuracy=(recall+1-fpr)/2 if both else None,
  precision=ratio(tp,tp+fp),fake_recall=recall,real_fpr=fpr,fake_f1=ratio(2*tp,2*tp+fp+fn),threshold=threshold,positive_class='FAKE')

def roc_tpr_at_fpr(labels,scores,target):
 if not 0<=target<=1:raise ValueError('Invalid FPR target')
 if len(set(labels))!=2:return dict(TPR=None,target_FPR=target,threshold_use='TEST_ROC_DIAGNOSTIC_NOT_DEPLOYMENT_CALIBRATION')
 classification_metrics(labels,scores,len(labels))
 fpr,tpr,_=roc_curve(np.array(labels)=='FAKE',scores,drop_intermediate=False)
 return dict(TPR=float(np.max(tpr[fpr<=target])),target_FPR=target,interpolation=False,
             threshold_use='TEST_ROC_DIAGNOSTIC_NOT_DEPLOYMENT_CALIBRATION')

def calibrate_fpr(calibration,target,test_ids=()):
 if not 0<=target<1:raise ValueError('Invalid FPR target')
 if not calibration or any(r['label'] not in ['REAL','FAKE'] for r in calibration):raise ValueError('Known calibration GT labels required')
 ids=[r['unit_id'] for r in calibration]
 if len(ids)!=len(set(ids)) or set(ids)&set(test_ids):raise ValueError('Calibration/Test unit overlap')
 real=[r['score'] for r in calibration if r['label']=='REAL']
 if not real or any(x is None for x in real):raise ValueError('Complete independent REAL calibration required')
 classification_metrics(['REAL']*len(real),real,len(real))
 values=sorted(real);allowed=math.floor(target*len(values))
 threshold=float(np.nextafter(values[len(values)-allowed-1],np.inf))
 observed=sum(x>=threshold for x in real)/len(real)
 return dict(threshold=threshold,target_FPR=target,calibration_REAL=len(real),calibration_FPR=observed,
             policy='strictly above empirical boundary; conservative ties; not a population-FPR guarantee',test_used=False)

def cluster_intervals(records,iterations=2000,seed=1208):
 if type(iterations) is not int or iterations<1:raise ValueError('Positive bootstrap budget required')
 groups={}
 for row in records:groups.setdefault(row.get('group_id') or row['unit_id'],[]).append(row)
 if len(groups)<2:return dict(roc_auc_95=None,ap_95=None,groups=len(groups),resampling_unit='group_id',valid_resamples=0,reason='At least two independent resampling groups required')
 keys=list(groups);rng=np.random.default_rng(seed);auc=[];ap=[]
 for _ in range(iterations):
  sample=[r for key in rng.choice(keys,len(keys),replace=True) for r in groups[key]]
  m=classification_metrics([r['label'] for r in sample],[r.get('score') for r in sample],len(sample))
  if m['roc_auc'] is not None:auc.append(m['roc_auc']);ap.append(m['ap'])
 return dict(roc_auc_95=np.quantile(auc,[.025,.975]).tolist() if auc else None,ap_95=np.quantile(ap,[.025,.975]).tolist() if ap else None,
             groups=len(keys),iterations=iterations,valid_resamples=len(auc),seed=seed,resampling_unit='group_id',interval='percentile95; conditional on observed groups; not identity certification')
