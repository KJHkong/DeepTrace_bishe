"""Train-only frozen normalization, never probabilities."""
import numpy as np

EPS=1e-12

def unit(array):
    a=np.asarray(array)
    if not np.issubdtype(a.dtype,np.number) or not a.size or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
        raise ValueError('Finite nonempty unit response required; do not repair raw maps')
    return a

def normalize(array,scale,method):
    a=unit(array)
    if not isinstance(scale,(int,float,np.number)) or not np.isfinite(scale) or scale<=0:
        raise ValueError('Frozen positive channel scale required')
    x=a.astype(np.float64)
    if method=='saturating':z=x/(x+scale+EPS)
    elif method=='robust_clip':z=np.clip(x/(scale+EPS),0,1)
    else:raise ValueError('Unregistered normalization')
    return z.astype(np.float32)

def fit_positive_scales(rows,min_samples=5,min_pixels=256):
    chunks=[];p95=[];ids=[]
    for row in rows:
        if row['split']!='train':continue
        v=unit(row['values']);v=v[v>0].astype(np.float32)
        if not len(v):continue
        chunks.append(v);p95.append(float(np.quantile(v,.95,method='linear')));ids.append(row['sample_id'])
    n=sum(len(x) for x in chunks)
    if len(ids)<min_samples or n<min_pixels:
        return dict(status='INSUFFICIENT_POSITIVE',pooled_positive_p95=None,median_sample_positive_p95=None,fit_sample_ids=ids,positive_pixels=n,positive_samples=len(ids))
    values=np.concatenate(chunks)
    return dict(status='CALIBRATED',pooled_positive_p95=float(np.quantile(values,.95,method='linear')),median_sample_positive_p95=float(np.median(p95)),fit_sample_ids=ids,positive_pixels=n,positive_samples=len(ids),quantile_method='numpy linear exact',eps=EPS)
