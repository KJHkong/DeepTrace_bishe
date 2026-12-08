"""Original weighted spatial agreement metrics."""
import numpy as np
from scipy.stats import rankdata

def weighted_correlation(x,y,w):
    a=x-np.average(x,weights=w);b=y-np.average(y,weights=w);den=np.sqrt(np.sum(w*a*a)*np.sum(w*b*b))
    return float(np.clip(np.sum(w*a*b)/den,-1,1)) if den>1e-20 else None

def spatial_metrics(prediction,reference,valid,*,prediction_threshold=.5,target_threshold=None,target_semantics,delta=.1):
    if reference is None:return None
    if target_semantics not in ['raw_response','normalized_response','native_binary_GT','human_reference']:raise ValueError('Explicit reference provenance/semantics required')
    if target_threshold is None:raise ValueError('Explicit target threshold required;raw not implicitly0.5')
    if not 0<=prediction_threshold<=1 or not 0<=target_threshold<=1 or not np.isfinite([prediction_threshold,target_threshold,delta]).all() or delta<=0:raise ValueError('Invalid fixed threshold/Huber delta')
    p=np.asarray(prediction,float);r=np.asarray(reference,float);v=np.asarray(valid,float)
    if p.shape!=r.shape or p.shape!=v.shape or p.ndim!=2:raise ValueError('Same two-dimensional coordinate raster required')
    if any(not np.isfinite(x).all() or x.min()<0 or x.max()>1 for x in [p,r,v]):raise ValueError('Finite unitresponse and fractionalvalid required;no minmaxrepair')
    keep=v>0
    if not keep.any():raise ValueError('Empty valid region')
    p,r,w=p[keep],r[keep],v[keep];a=p>=prediction_threshold;b=r>=target_threshold
    intersection=float(w[a&b].sum());pa=float(w[a].sum());ra=float(w[b].sum());total=float(w.sum());union=pa+ra-intersection
    div=lambda x,y:float(x/y) if y else None
    error=np.abs(p-r);huber=np.where(error<=delta,.5*error**2,delta*(error-.5*delta))
    return dict(iou=div(intersection,union),dice=div(2*intersection,pa+ra),mask_precision=div(intersection,pa),mask_recall=div(intersection,ra),mask_f1=div(2*intersection,pa+ra),predicted_area_ratio=pa/total,reference_coverage=div(intersection,ra),reference_area_coverage=ra/total,reference_area_coverage_definition='reference area / valid area;also called reference_area_ratio',valid_weight=total,valid_cells=int(keep.sum()),intersection_area=intersection,predicted_area=pa,reference_area=ra,both_empty=pa==ra==0,masked_l1=float(np.sum(w*error)/total),masked_huber=float(np.sum(w*huber)/total),huber_delta=delta,pearson=weighted_correlation(p,r,w),spearman=weighted_correlation(rankdata(p),rankdata(r),w),prediction_threshold=prediction_threshold,target_threshold=target_threshold,target_semantics=target_semantics,metrics_scope='agreement_with_reference;notautomaticallylocalizationaccuracy')
