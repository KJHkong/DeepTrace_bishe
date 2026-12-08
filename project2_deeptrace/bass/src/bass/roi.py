"""After-only soft parsing priors, not forgery GT."""
import cv2
import numpy as np

GROUPS=dict(skin=[1],eyebrows=[2,3],eyes=[4,5],nose=[10],mouth=[11,12,13],ears_glasses=[6,7,8])

FACE=[1,2,3,4,5,6,7,8,10,11,12,13]

ORGANS=[2,3,4,5,10,11,12,13]

def restore_probabilities(prob,crop,shape):
    if not isinstance(prob,np.ndarray) or prob.dtype!=np.float32 or prob.ndim!=3 or prob.shape[0]!=19 or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:raise ValueError('Invalid19-class probability raster')
    if not np.allclose(prob.sum(0),1,atol=1e-5,rtol=0):raise ValueError('Class probabilities must sum1')
    if len(crop)!=4 or any(type(v) is not int for v in crop):raise ValueError('Integer crop coordinates required')
    x0,y0,x1,y1=crop;h,w=shape
    if x0<0 or y0<0 or x1>w or y1>h or x1<=x0 or y1<=y0:raise ValueError('ROI crop out of raster')
    out=np.zeros((19,h,w),np.float32)
    for c in range(19):out[c,y0:y1,x0:x1]=cv2.resize(prob[c],(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR)
    return out

def semantic_rois(prob,radius):
    if not isinstance(prob,np.ndarray) or prob.shape[0]!=19 or prob.ndim!=3 or prob.dtype!=np.float32 or not np.isfinite(prob).all() or prob.min()<0 or prob.max()>1:raise ValueError('Invalid restored probabilities')
    if type(radius) is not int or radius<1:raise ValueError('Fixed positive boundary radius required')
    face=np.clip(prob[FACE].sum(0),0,1).astype(np.float32);organs=np.clip(prob[ORGANS].sum(0),0,1).astype(np.float32)
    if face.sum(dtype=np.float64)<=1e-6:raise ValueError('EMPTY_FACE_ROI;no zero ROI imputation')
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,2*radius+1));boundary=cv2.dilate(face,k,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(np.float32)
    rois=dict(face=face,organs=organs,boundary=boundary)
    for group,labels in GROUPS.items():rois[group]=np.clip(prob[labels].sum(0),0,1).astype(np.float32)
    rois['boundary_ring']=np.clip(boundary-face,0,1).astype(np.float32)
    counts=np.bincount(prob.argmax(0).ravel(),minlength=19)
    info=dict(source='BiSeNet19 soft semantic probabilities',face_classes=FACE,organ_classes=ORGANS,groups=GROUPS,boundary_radius=radius,boundary_rule='grayscale dilation fixed ellipse radius=max(2,round(0.1*detected box maxSide));outside extension included',missing_argmax_organs=[name for name in ['eyes','eyebrows','nose','mouth'] if sum(int(counts[c]) for c in GROUPS[name])==0],argmax_counts=counts.tolist(),is_GT=False)
    return rois,info
