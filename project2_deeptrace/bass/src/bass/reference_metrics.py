"""Frozen external-reference helpers."""
import numpy as np
from scipy.stats import spearmanr

def check_maps(pred, reference, valid):
    pred=np.asarray(pred);valid=np.asarray(valid,bool)
    if pred.shape!=valid.shape or pred.ndim!=2 or not valid.any():
        raise ValueError('Nonempty 2D common coordinate/valid region required')
    for array in [pred]+([] if reference is None else [np.asarray(reference)]):
        if array.shape!=pred.shape or not np.isfinite(array).all() or array.min()<0 or array.max()>1:
            raise ValueError('Finite same-shape [0,1] response required; no implicit rescale')
    return pred,valid

def overlap_iou(a,b,valid):
    a=np.asarray(a,bool)&valid;b=np.asarray(b,bool)&valid
    union=np.count_nonzero(a|b)
    return float(np.count_nonzero(a&b)/union) if union else 1.0

def correlations(a,b):
    a=np.asarray(a,np.float64).ravel();b=np.asarray(b,np.float64).ravel()
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Correlation vectors invalid')
    varying=len(a)>=3 and np.ptp(a)>1e-12 and np.ptp(b)>1e-12
    denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
    return dict(pearson=float(np.corrcoef(a,b)[0,1]) if varying else None,
                # scipy1.9 returns SpearmanrResult(correlation,pvalue).
                spearman=float(np.clip(spearmanr(a,b)[0],-1,1)) if varying else None,
                cosine=float(np.clip(np.dot(a,b)/denominator,-1,1)) if denominator else None,pixels=len(a))

def diversity(existing,candidate,valid,threshold=.1,roi=None):
    check_maps(existing,candidate,valid)
    region=np.asarray(valid,bool)&(np.asarray(roi,bool) if roi is not None else ((existing>=threshold)|(candidate>=threshold)))
    corr=correlations(existing[region],candidate[region]);rho=corr['spearman']
    return dict(corr,score=100*(1-abs(rho)) if rho is not None else None,
                region='verified_face_ROI' if roi is not None else 'union_of_thresholded_responses',
                common_zero_background_excluded=True)
