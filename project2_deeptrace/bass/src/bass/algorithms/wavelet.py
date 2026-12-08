"""Frozen Haar Subband2."""
import numpy as np
import pywt
from .contracts import check_pair

def unit(array):
    a=np.clip(array,0,1);a[np.abs(a)<1e-12]=0
    return a.astype(np.float32)

def inputs(before,after,level):
    check_pair(before,after)
    if type(level) is not int or level not in [1,2]:raise ValueError('Only frozen Haar levels1/2')
    h,w=before.shape[:2];size=2**level;pad=[(-h)%size,(-w)%size]
    if min(h,w)<4:raise ValueError('Wavelet pair needs at least4x4 pixels')
    gray=lambda a:(.299*a[...,0]+.587*a[...,1]+.114*a[...,2])/255
    a=np.pad(gray(before.astype(np.float64)),((0,pad[0]),(0,pad[1])),mode='symmetric')
    b=np.pad(gray(after.astype(np.float64)),((0,pad[0]),(0,pad[1])),mode='symmetric')
    info=dict(wavelet='haar',level=level,gray='BT.601 float64 unit RGB',mode='periodization after bottom/right symmetric padding',padding_bottom_right=pad,origin=[0,0],restore='repeat coefficient over anchored2^j footprint;crop added bottom/right only',numeric_floor=1e-12,no_minmax=True,probability=False)
    return a,b,(h,w),info

def subband_difference(before,after,level):
    a,b,shape,info=inputs(before,after,level);x=pywt.wavedec2(a,'haar',mode='periodization',level=level);y=pywt.wavedec2(b,'haar',mode='periodization',level=level);parts={};values=[]
    for j in range(1,level+1):
        index=level-j+1;responses=[]
        for label,c,d in zip(['cH','cV','cD'],x[index],y[index]):
            response=np.abs(c-d)/(2**j);m=np.repeat(np.repeat(response,2**j,axis=0),2**j,axis=1)[:shape[0],:shape[1]]
            parts['L'+str(j)+'_'+label]=unit(m);responses.append(m)
        values.append(np.mean(responses,axis=0))
    info.update(family='Wavelet Subband Difference',normalization='abs coefficient delta /2^j;fixed Haar L1 bound',level_weights=[1/level]*level,direction_weights=[1/3]*3,directions='cH=H axis0/L axis1,cV=L axis0/H axis1,cD=HH',classification_network_reproduced=False)
    return unit(np.mean(values,axis=0)),parts,info
