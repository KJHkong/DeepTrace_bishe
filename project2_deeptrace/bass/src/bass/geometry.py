"""Unchanged joint geometry and conditional area pooling."""
import cv2
import numpy as np
from .normalization import unit,EPS

class JointTransform:
    def __init__(self,mode='letterbox',size=224,matrix=None):
        if mode not in ['letterbox','center_crop','affine'] or type(size) is not int or size<1:raise ValueError('Explicit supported geometry required')
        self.mode,self.size=mode,size;self.affine=np.asarray(matrix,dtype=float) if matrix is not None else None
        if mode=='affine' and (self.affine is None or self.affine.shape!=(3,3) or not np.isfinite(self.affine).all() or abs(np.linalg.det(self.affine))<1e-12 or not np.allclose(self.affine[2],[0,0,1])):raise ValueError('Explicit nonsingular pixel affine required')
    def plan(self,shape):
        h,w=shape
        if min(h,w)<1:raise ValueError('Invalid source raster')
        if self.mode=='affine':return dict(version='joint_pixel_center_v1',profile='recorded_affine'+str(self.size)+'_v1',mode='affine',input_hw=[h,w],output_hw=[self.size]*2,matrix=self.affine.tolist(),inverse=np.linalg.inv(self.affine).tolist(),resize_interpolation='LINEAR',padding_valid0=True,historical_face_aligned_feature_compatible=False,downstream_geometry_confirmation='REQUIRES_SHA_BOUND_TRANSFORM_RECEIPT',estimated_alignment=False)
        s=(min if self.mode=='letterbox' else max)(self.size/w,self.size/h)
        nw,nh=max(1,round(w*s)),max(1,round(h*s));sx,sy=nw/w,nh/h
        if self.mode=='letterbox':
            l,t=(self.size-nw)//2,(self.size-nh)//2;crop=[0,0,nw,nh];padding=[l,t,self.size-nw-l,self.size-nh-t];dx,dy=l,t
        else:
            l,t=(nw-self.size)//2,(nh-self.size)//2;crop=[l,t,l+self.size,t+self.size];padding=[0]*4;dx,dy=-l,-t
        matrix=np.array([[sx,0,dx+(sx-1)/2],[0,sy,dy+(sy-1)/2],[0,0,1]],float)
        return dict(version='joint_pixel_center_v1',profile='whole_image_'+self.mode+str(self.size)+'_v1',mode=self.mode,input_hw=[h,w],output_hw=[self.size]*2,resized_wh=[nw,nh],crop_xyxy=crop,padding_ltrb=padding,matrix=matrix.tolist(),inverse=np.linalg.inv(matrix).tolist(),resize_interpolation='AREA_if_downsample_else_LINEAR',mask_rule='resize(M*V)/resize(V);padding_valid0',historical_face_aligned_feature_compatible=False,downstream_geometry_confirmation='PENDING',estimated_alignment=False)
    def canvas(self,array,plan):
        h,w=array.shape[:2]
        if [h,w]!=plan['input_hw']:raise ValueError('Wrong raster for joint transform')
        if plan['mode']=='affine':return cv2.warpAffine(array,np.asarray(plan['matrix'])[:2],(self.size,self.size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
        nw,nh=plan['resized_wh'];inter=cv2.INTER_AREA if nw<w or nh<h else cv2.INTER_LINEAR
        a=cv2.resize(array,(nw,nh),interpolation=inter)
        if plan['mode']=='center_crop':
            l,t,r,b=plan['crop_xyxy'];return a[t:b,l:r].copy()
        l,t,r,b=plan['padding_ltrb'];out=np.zeros((self.size,self.size)+a.shape[2:],a.dtype);out[t:t+nh,l:l+nw]=a;return out
    def apply(self,image,soft,valid):
        m=unit(soft).astype(np.float32);v=unit(valid).astype(np.float32)
        if m.ndim!=2 or m.shape!=v.shape or image.shape[:2]!=m.shape:raise ValueError('Joint image/map/valid raster mismatch')
        plan=self.plan(m.shape);den=self.canvas(v,plan);num=self.canvas(m*v,plan);out=np.divide(num,den,out=np.zeros_like(num),where=den>0)
        return self.canvas(image,plan),np.clip(out,0,1),np.clip(den,0,1),plan
    def map(self,soft,valid,plan=None):
        m=unit(soft).astype(np.float32);v=unit(valid).astype(np.float32)
        if m.ndim!=2 or m.shape!=v.shape:raise ValueError('Map/valid shape mismatch')
        plan=plan or self.plan(m.shape);den=self.canvas(v,plan);num=self.canvas(m*v,plan)
        return np.clip(np.divide(num,den,out=np.zeros_like(num),where=den>0),0,1),np.clip(den,0,1)

def valid_area_pool(soft,valid,grid=16):
    m=unit(soft).astype(np.float64);v=unit(valid).astype(np.float64)
    if m.ndim!=2 or m.shape!=v.shape or type(grid) is not int or grid<1 or min(m.shape)%grid or max(m.shape)%grid:
        raise ValueError('Shared raster divisible by patch grid required')
    h,w=m.shape;bh,bw=h//grid,w//grid;den=v.reshape(grid,bh,grid,bw).mean((1,3));num=(m*v).reshape(grid,bh,grid,bw).mean((1,3))
    target=np.divide(num,den+EPS,out=np.zeros_like(num),where=den>0)
    return target.astype(np.float32),den.astype(np.float32)
