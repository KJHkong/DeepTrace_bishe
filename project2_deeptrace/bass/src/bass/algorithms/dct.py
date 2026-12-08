"""Frozen DCT8 AC bands; not F3-Net."""
import cv2
import numpy as np
from .contracts import check_pair

def band_masks():
    u,v=np.indices((8,8));s=u+v
    return dict(low=(s>=1)&(s<=3),mid=(s>=4)&(s<=7),high=s>=8)

def dct_difference(before,after):
    check_pair(before,after);height,width=before.shape[:2];pad_h=(-height)%8;pad_w=(-width)%8
    a=cv2.cvtColor(before.astype(np.float32)/255,cv2.COLOR_RGB2GRAY);b=cv2.cvtColor(after.astype(np.float32)/255,cv2.COLOR_RGB2GRAY)
    a=cv2.copyMakeBorder(a,0,pad_h,0,pad_w,cv2.BORDER_REFLECT_101);b=cv2.copyMakeBorder(b,0,pad_h,0,pad_w,cv2.BORDER_REFLECT_101)
    bands=band_masks();block_maps={name:np.empty((a.shape[0]//8,a.shape[1]//8),np.float32) for name in bands}
    for y in range(0,a.shape[0],8):
        for x in range(0,a.shape[1],8):
            delta=cv2.dct(b[y:y+8,x:x+8])-cv2.dct(a[y:y+8,x:x+8])
            for name,mask in bands.items():block_maps[name][y//8,x//8]=np.sqrt(np.sum(delta[mask].astype(np.float64)**2))/8
    parts={name:np.clip(np.repeat(np.repeat(value,8,axis=0),8,axis=1)[:height,:width],0,1).astype(np.float32) for name,value in block_maps.items()}
    soft=np.mean(list(parts.values()),axis=0).astype(np.float32)
    return soft,parts,dict(block=[8,8],stride=8,origin=[0,0],padding_bottom_right=[pad_h,pad_w],padding='REFLECT_101',
        transform='orthonormal DCT-II;OpenCV dct',color='float unit RGB->BT.601 gray',DC_excluded=True,
        bands={'low':'1<=u+v<=3','mid':'4<=u+v<=7','high':'8<=u+v<=14'},band_counts={n:int(m.sum()) for n,m in bands.items()},
        normalization='L2 norm of delta coefficients per band /8;Parseval unit difference Frobenius bound8',
        aggregation='equal mean3 bands;not trained/tuned',restore='repeat each block score across its original8x8 footprint;crop only added right/bottom pad',
        F3Net_reproduction=False,probability=False,no_minmax=True)
