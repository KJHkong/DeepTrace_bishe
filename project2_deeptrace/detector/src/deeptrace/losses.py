"""Original continuous weak-response Huber losses."""
import torch
from torch.nn import functional as F

def response_loss(logits,target,coverage,available,channel_weights,*,mode,thresholds,foreground_weights=None,delta=.1):
    if logits.shape!=target.shape or logits.ndim!=4:raise ValueError('Matching[B,C,H,W]required')
    b,c,h,w=logits.shape
    if coverage.shape not in [(b,1,h,w),(b,c,h,w)] or available.shape!=(b,c) or available.dtype!=torch.bool:raise ValueError('Explicitcoverageandavailabilityrequired')
    if any(not torch.isfinite(x).all() for x in [logits,target,coverage]) or target.min()<0 or target.max()>1 or coverage.min()<0 or coverage.max()>1:raise ValueError('Finiteunitresponsesrequired;nosanitization')
    weights=logits.new_tensor(channel_weights);threshold=logits.new_tensor(thresholds)
    if weights.shape!=(c,) or threshold.shape!=(c,) or not torch.isfinite(weights).all() or not torch.isfinite(threshold).all() or weights.min()<0 or threshold.min()<0 or threshold.max()>1 or delta<=0:raise ValueError('Invalidfrozenchannelbudgetorthreshold')
    valid=coverage*available[:,:,None,None];error=F.huber_loss(torch.sigmoid(logits),target,reduction='none',delta=delta);dims=(0,2,3)
    foreground=target>=threshold[None,:,None,None]
    if mode=='huber':
        den=valid.sum(dims);per=(error*valid).sum(dims)/den.clamp_min(1e-12)
    elif mode=='foreground_weighted':
        factor=logits.new_tensor(foreground_weights)
        if factor.shape!=(c,) or not torch.isfinite(factor).all() or factor.min()<1:raise ValueError('Train-onlyfiniteforegroundweights>=1required')
        valid=valid*torch.where(foreground,factor[None,:,None,None],torch.ones_like(target));den=valid.sum(dims);per=(error*valid).sum(dims)/den.clamp_min(1e-12)
    elif mode=='partition':
        vf=valid*foreground;vb=valid*~foreground;nf=vf.sum(dims);nb=vb.sum(dims);parts=(nf>0).to(logits.dtype)+(nb>0).to(logits.dtype)
        per=((error*vf).sum(dims)/nf.clamp_min(1e-12)+(error*vb).sum(dims)/nb.clamp_min(1e-12))/parts.clamp_min(1);den=nf+nb
    else:raise ValueError('Unknownpreregisteredloss')
    active=weights*(den>0)
    if active.sum()<=0:raise ValueError('Noavailablepositivesupport')
    return (active*per).sum()/active.sum()
