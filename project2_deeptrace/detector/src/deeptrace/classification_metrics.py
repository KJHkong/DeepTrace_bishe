"""FAKE-positive classification, threshold0.5, no missing imputation."""
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score

def ratio(a,b):return float(a/b) if b else None

def binary_metrics(labels,scores,planned,threshold=.5):
    if len(labels)!=len(scores) or planned<len(labels) or type(planned) is not int or planned<=0:raise ValueError('Explicit positive planned denominator required')
    if threshold!=.5:raise ValueError('Classification benchmark threshold frozen at0.5')
    if any(x not in ['REAL','FAKE'] for x in labels):raise ValueError('REAL/FAKE GT required')
    valid=[]
    for label,score in zip(labels,scores):
        if score is None:continue
        if isinstance(score,(bool,str)) or not np.isfinite(score) or not 0<=score<=1:raise ValueError('Invalid continuous FAKE score;never repair')
        valid.append((label=='FAKE',float(score)))
    y=np.array([x[0] for x in valid],bool);s=np.array([x[1] for x in valid],float);p=s>=threshold
    tp=int(np.sum(y&p));tn=int(np.sum(~y&~p));fp=int(np.sum(~y&p));fn=int(np.sum(y&~p));n=len(valid)
    recall=ratio(tp,tp+fn);real_recall=ratio(tn,tn+fp);auc=float(roc_auc_score(y,s)) if n and len(set(y))==2 else None
    return dict(planned=planned,valid=n,failed_or_missing=planned-n,coverage=n/planned,TP=tp,TN=tn,FP=fp,FN=fn,accuracy=ratio(tp+tn,n),balanced_accuracy=(recall+real_recall)/2 if recall is not None and real_recall is not None else None,roc_auc=auc,ap=float(average_precision_score(y,s)) if n and y.any() else None,precision=ratio(tp,tp+fp),recall=recall,fake_recall=recall,real_fpr=ratio(fp,fp+tn),f1=ratio(2*tp,2*tp+fp+fn),threshold=.5,positive_class='FAKE',confusion_matrix=[[tn,fp],[fn,tp]],confusion_matrix_axes='rowsGT_REAL_FAKE;columnsPred_REAL_FAKE')

def aggregate_video(frames):
    if len(frames)>4 or len({r['sample_id'] for r in frames})!=len(frames):raise ValueError('Exactlyfour distinct planned frames;no padding orduplicates')
    if len({r['label'] for r in frames})!=1:raise ValueError('Video mixed GT')
    if any(r['label'] not in ['REAL','FAKE'] for r in frames):raise ValueError('Bad label')
    good=[r for r in frames if r['status']=='VALID' and r['score'] is not None]
    complete=len(good)==len(frames)==4
    for r in good:
        if not np.isfinite(r['score']) or not 0<=r['score']<=1:raise ValueError('Bad valid frame score')
    score=float(np.mean([r['score'] for r in good])) if complete else None
    return dict(status='VALID' if complete else 'INCOMPLETE',label=frames[0]['label'],score=score,prediction=('FAKE' if score>=.5 else 'REAL') if score is not None else None,planned_frames=4,available_frames=len(frames),valid_frames=len(good),frame_sample_ids=[r['sample_id'] for r in frames],aggregation='mean_four_p_FAKE_then_threshold0.5',partial_frame_mean_used=False)
