"""Original frozen-cache computations; device/runtime policy separate."""
import numpy as np
import torch
from .models import LocalizationHead,MultiHead
from drsf_common.io import read,rows,check
from bass.pipeline import validate_pairs

class TrainingData:
    def __init__(self,manifest,feature_manifest,channels,variant,controls=None):
        self.rows=rows(check(manifest))+(rows(check(controls)) if controls else []);features={r['sample_id']:r for r in rows(check(feature_manifest))};self.channels=channels;self.variant=variant;self.lookup={r['sample_id']:i for i,r in enumerate(self.rows)}
        validate_pairs(self.rows)
        feature_records=rows(check(feature_manifest))
        if len(features)!=len(feature_records):raise ValueError('Duplicate feature sample identity')
        x=[];targets=[];coverage=[];availability=[]
        for row in self.rows:
            feature=features[row['sample_id']]
            if feature['image_sha256']!=row['after_sha256'] or feature['geometry']!=row['feature_geometry']:raise ValueError('Featureimagegeometryconflict')
            a=np.load(check(feature['feature']),allow_pickle=False)
            if a.dtype!=np.float16 or a.shape!=(1024,16,16) or not np.isfinite(a).all():raise ValueError('Invalidfrozenfeaturecache')
            x.append(a)
            with np.load(check(row['spatial_map_paths']['patch16']),allow_pickle=False) as z:
                available=[bool(row.get('raw_channel_availability',row['channel_availability'])[c] if variant=='raw' else row['channel_availability'][c]) for c in channels];availability.append(available);coverage.append(z['valid_patch_coverage'][None].copy())
                # A finite tensor slot for absent channels is masked out; the
                # archive and manifest retain None/absence, never a validzeroGT.
                targets.append(np.stack([z[variant+'__'+c] if ok else np.zeros((16,16),np.float32) for c,ok in zip(channels,available)]))
        self.features=np.stack(x);del x;self.targets=np.stack(targets);self.coverage=np.stack(coverage);self.available=np.array(availability,bool)
        self.splits={s:np.array([i for i,r in enumerate(self.rows) if r['split']==s],np.int64) for s in ['train','validation','test']+(['control'] if controls else [])}
        if any(not len(v) for v in self.splits.values()):raise ValueError('Allthreegroupedsplitsrequired')
    def batch(self,indices,device):
        return [torch.from_numpy(a[indices].copy()).to(device=device,dtype=torch.float32 if k<3 else torch.bool) for k,a in enumerate([self.features,self.targets,self.coverage,self.available])]
    def train_mean(self):
        ids=self.splits['train'];w=self.coverage[ids]*self.available[ids,:,None,None];den=w.sum(0);return np.divide((self.targets[ids]*w).sum(0),den,out=np.zeros_like(den),where=den>0)

def channel_thresholds(channels,variant):return [.5 if variant!='raw' or c=='df2' else .1 for c in channels]

def distributions(data):
    ids=data.splits['train'];w=data.coverage[ids]*data.available[ids,:,None,None];thresholds=np.array(channel_thresholds(data.channels,data.variant))[None,:,None,None];fg=(data.targets[ids]>=thresholds)*w;total=w.sum((0,2,3));positive=fg.sum((0,2,3));fraction=np.divide(positive,total,out=np.zeros_like(total),where=total>0);factors=np.clip(np.divide(total-positive,positive,out=np.ones_like(total)*20,where=positive>0),1,20)
    return dict(foreground_fraction=fraction.tolist(),foreground_weights=factors.tolist(),thresholds=thresholds.reshape(-1).tolist(),fit_split='trainonly',weight_cap=20)

def create_head(channels,seed):
    torch.manual_seed(seed)
    base=LocalizationHead()
    if len(channels)==1:return base
    torch.manual_seed(seed);multi=MultiHead(len(channels));multi.decoder[0].load_state_dict(base.layers[0].state_dict())
    # Identical initial filters, independent parameter storage. This preserves
    # common-channel initialization when H1/H3 are inserted in the nine-bank.
    for head in multi.heads:head.load_state_dict(base.layers[2].state_dict())
    return multi

def infer(head,data,indices,device,batch_size=64,guard=None):
    result=[];head.eval()
    with torch.no_grad():
        for begin in range(0,len(indices),batch_size):
            if guard is not None:guard()
            ids=indices[begin:begin+batch_size];x=torch.from_numpy(data.features[ids].copy()).to(device=device,dtype=torch.float32);p=torch.sigmoid(head(x)).cpu().numpy()
            if not np.isfinite(p).all():raise ValueError('Nonfiniteheadprediction')
            result.append(p)
    return np.concatenate(result)

def validation_objective(predictions,data,indices):
    # Fixed train-independent partition objective for loss/checkpoint selection,
    # computed on Validation only; Internal Test is never inspected by selector.
    totals=[];thresholds=channel_thresholds(data.channels,data.variant)
    for j,c in enumerate(data.channels):
        cells=[]
        for p,i in zip(predictions,indices):
            if not data.available[i,j]:continue
            t=data.targets[i,j];w=data.coverage[i,0];error=abs(p[j]-t);h=np.where(error<=.1,.5*error**2,.1*(error-.05));fg=t>=thresholds[j];parts=[]
            for mask in [fg,~fg]:
                den=(w*mask).sum()
                if den>0:parts.append(float((h*w*mask).sum()/den))
            if parts:cells.append(float(np.mean(parts)))
        totals.append(float(np.mean(cells)) if cells else None)
    # Used by current single-channel selector. Multihead reports allperchannel;
    # it does not claim this vector is9 independentvotes.
    return totals

def validation_region_diagnostics(predictions,data,indices):
    result=[];thresholds=channel_thresholds(data.channels,data.variant)
    for j,c in enumerate(data.channels):
        available=data.available[indices,j];p=predictions[:,j];w=data.coverage[indices,0];regions=(p>=thresholds[j])&(w>0);nonempty=regions.any((1,2));area=(regions*w).sum((1,2))/w.sum((1,2));reference=(data.targets[indices,j]>=thresholds[j])&(w>0)
        result.append(dict(channel=c,threshold=thresholds[j],prediction_nonempty_ratio=float(nonempty.mean()),predicted_area_ratio=float(area.mean()),prediction_maximum=float(p.max()),available_references=int(available.sum()),nonempty_available_reference_N=int((reference.any((1,2))&available).sum())))
    return result
