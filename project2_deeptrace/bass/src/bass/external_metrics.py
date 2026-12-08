"""D1/D2 ranking: HiFi+Omni, not DF2 self-support."""
import math
import numpy as np
from .reference_metrics import correlations,overlap_iou

def raw_topk(score,valid,fraction):
    score=np.asarray(score);valid=np.asarray(valid,bool)
    if score.ndim!=2 or score.shape!=valid.shape or not valid.any() or not np.isfinite(score).all() or not 0<fraction<=1:
        raise ValueError('Finite native2D score/common valid/area fraction required')
    ids=np.flatnonzero(valid);values=score.flat[ids];info=dict(status='VALID',valid_pixels=len(ids),fraction=fraction,tie_policy='stable descending then row-major',normalization='NONE')
    if np.ptp(values)<=1e-12:return None,dict(info,status='CONSTANT_UNINFORMATIVE',selected=0)
    k=max(1,math.ceil(len(ids)*fraction));order=np.argsort(-values,kind='stable');mask=np.zeros(score.size,bool);mask[ids[order[:k]]]=True
    cut=values[order[k-1]];ties=values==cut
    return mask.reshape(score.shape),dict(info,selected=k,cut_value=float(cut),tie_cut=int((values[order[:k]]==cut).sum())<int(ties.sum()))

def external_agreement(candidate,reference,valid,fraction):
    c,ci=raw_topk(candidate,valid,fraction);r,ri=raw_topk(reference,valid,fraction)
    rho=correlations(candidate[valid],reference[valid])['spearman'];iou=overlap_iou(c,r,valid) if c is not None and r is not None else None
    return dict(score=100*(.5*iou+.5*(rho+1)/2) if iou is not None and rho is not None else None,
                topk_iou=iou,soft_spearman=rho,candidate_topk=ci,reference_topk=ri)

def business_complementarity(existing,candidate,references,valid,fraction):
    e,ei=raw_topk(existing,valid,fraction);c,ci=raw_topk(candidate,valid,fraction)
    masks={name:raw_topk(score,valid,fraction)[0] for name,score in references.items()}
    informative={name:mask for name,mask in masks.items() if mask is not None}
    result=dict(budget=fraction,models_inferred=len(references),models_available=len(informative),score=None,novelty=None,
                support_hifinet=None,support_omnifd=None,support_mean=None,joint_support=None,
                formula='100*sqrt(Novelty*mean(available_model_supports));average support BEFORE sqrt')
    if e is None or c is None:return dict(result,status='UNINFORMATIVE_CANDIDATE')
    novel=c&~e;pixels=int(novel.sum());novelty=float(pixels/c.sum()) if c.sum() else 0
    supports={name:float((novel&mask).sum()/pixels) if pixels else None for name,mask in informative.items()}
    present=[support for support in supports.values() if support is not None];mean=float(np.mean(present)) if present else None
    joint=float((novel&informative['hifinet']&informative['omnifd']).sum()/pixels) if pixels and {'hifinet','omnifd'}<=set(informative) else None
    result.update(novelty=novelty,novel_pixels=pixels,candidate_pixels=int(c.sum()),support_hifinet=supports.get('hifinet'),support_omnifd=supports.get('omnifd'),
                  support_mean=mean,joint_support=joint,
                  score=100*math.sqrt(novelty*mean) if mean is not None else 0.0 if informative and not pixels else None,
                  status='VALID' if informative else 'NO_INFORMATIVE_REFERENCE')
    return result
