import numpy as np
from .reference_metrics import diversity

def positive_support(novel,positives,valid):
    novel=np.asarray(novel,bool)&np.asarray(valid,bool);denominator=int(novel.sum());result=dict(novel_pixels=denominator)
    for model,mask in positives.items():
        if np.asarray(mask).shape!=novel.shape:raise ValueError('Official positive mask grid mismatch')
        result['PPS_'+model]=float(np.count_nonzero(novel&np.asarray(mask,bool))/denominator) if denominator else None
    result['PPS_joint']=float(np.count_nonzero(novel&np.asarray(positives['hifinet'],bool)&np.asarray(positives['omnifd'],bool))/denominator) if denominator and {'hifinet','omnifd'}<=set(positives) else None
    return result

def evidence_diversity(baseline,candidate,valid):
    return diversity(baseline,candidate,valid,threshold=.1)
