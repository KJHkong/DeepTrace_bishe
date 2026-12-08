"""Frozen classifier plus independent localization numeric cores."""
import torch
from torch import nn
from torch.nn import functional as F

def _spatial(x):
    if x.ndim!=4 or tuple(x.shape[1:])!=(1024,16,16) or not torch.isfinite(x).all():raise ValueError('Finite [B,1024,16,16] frozen CLIP patches required')

class LocalizationHead(nn.Module):
    def __init__(self):
        super().__init__();self.layers=nn.Sequential(nn.Conv2d(1024,128,1),nn.ReLU(),nn.Conv2d(128,1,1))
    def forward(self,x):_spatial(x);return self.layers(x)

class MultiHead(nn.Module):
    """Shared1024→128 decoder and independent output filters; not trained now."""
    def __init__(self,n):
        super().__init__()
        if n not in [5,9]:raise ValueError('Prepared five/nine-channel configs only')
        self.decoder=nn.Sequential(nn.Conv2d(1024,128,1),nn.ReLU());self.heads=nn.ModuleList([nn.Conv2d(128,1,1) for _ in range(n)])
    def forward(self,x):_spatial(x);z=self.decoder(x);return torch.cat([head(z) for head in self.heads],dim=1)

def masked_loss(logits,target,coverage,available,channel_weights,kind='huber',delta=.1):
    if logits.shape!=target.shape or logits.ndim!=4:raise ValueError('Matching[B,C,H,W] logits andtargets required')
    b,c,h,w=logits.shape
    if coverage.shape not in [(b,1,h,w),(b,c,h,w)] or available.shape!=(b,c) or available.dtype!=torch.bool:raise ValueError('Explicit fractional coverage and boolean[B,C] availability required')
    if not all(torch.isfinite(x).all() for x in [logits,target,coverage]) or target.min()<0 or target.max()>1 or coverage.min()<0 or coverage.max()>1:raise ValueError('Nonfinite/out-of-unit training input;do notsanitize')
    cw=logits.new_tensor(channel_weights)
    if cw.shape!=(c,) or not torch.isfinite(cw).all() or cw.min()<0 or cw.sum()<=0:raise ValueError('Explicit nonnegative channel budget required')
    p=torch.sigmoid(logits)
    if kind=='l1':element=torch.abs(p-target)
    elif kind=='huber':
        if delta<=0:raise ValueError('Positive Huber delta required')
        element=F.huber_loss(p,target,reduction='none',delta=delta)
    else:raise ValueError('Only response-regression L1/Huber;no implicitKL')
    weights=coverage*available[:,:,None,None];den=weights.sum((0,2,3));active=den>0;cw=cw*active
    if cw.sum()<=0:raise ValueError('No available positive-weight support')
    per_channel=(element*weights).sum((0,2,3))/den.clamp_min(1e-12)
    return (cw*per_channel).sum()/cw.sum()

class FrozenLocalization(nn.Module):
    """Classification input is never replaced by the localization geometry.

    With a native face-aligned classifier input, a separate whole-image tensor
    must be supplied for localization. Same-input tests prove numerical path
    preservation, not service preprocessing equivalence.
    """
    def __init__(self,detector,head=None):
        super().__init__();self.detector=detector.eval();self.localization_head=head or LocalizationHead();self.captured=None
        for p in detector.parameters():p.requires_grad_(False)
        self.hook=detector.backbone.register_forward_hook(self._capture)
    def _capture(self,module,args,output):
        token=output['last_hidden_state']
        if token.ndim!=3 or tuple(token.shape[1:])!=(257,1024) or not torch.isfinite(token).all():raise ValueError('Finite native224 tokens1CLS+256 required')
        self.captured=token[:,1:].transpose(1,2).reshape(token.shape[0],1024,16,16).detach()
    def train(self,mode=True):
        super().train(mode);self.detector.eval();return self
    def extract(self,pixels,geometry='whole_image_letterbox224_v1'):
        if geometry!='whole_image_letterbox224_v1':raise ValueError('Localization feature geometry mismatch')
        self.captured=None
        with torch.no_grad():self.detector.backbone(pixels)
        if self.captured is None:raise ValueError('No finite patch feature captured')
        return self.captured
    def forward(self,data,*,classification_geometry,localization_pixels=None):
        if localization_pixels is None and classification_geometry!='whole_image_letterbox224_v1':raise ValueError('Native classification requires separate localization input;never mix geometries')
        self.captured=None
        with torch.no_grad():original=self.detector(data,inference=True)
        spatial=self.captured if localization_pixels is None else self.extract(localization_pixels)
        if spatial is None:raise ValueError('No localization features')
        return dict(**original,loc_logits=self.localization_head(spatial))
    def close(self):
        if self.hook is not None:self.hook.remove();self.hook=None
