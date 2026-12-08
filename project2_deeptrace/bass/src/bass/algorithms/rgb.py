"""Final RGB numeric core."""
import cv2
import numpy as np

def paired_difference(before,after,threshold=.1):
    if before.shape!=after.shape or before.ndim!=3 or before.shape[2]!=3:raise ValueError('PAIR_SHAPE_MISMATCH')
    if not isinstance(threshold,(int,float)) or not np.isfinite(threshold) or not 0<threshold<=1:raise ValueError('threshold must be finite in(0,1]')
    # Cast BEFORE subtraction; convert absolute delta, not absolute grayscale delta.
    delta=np.abs(after.astype(np.float32)-before.astype(np.float32))
    soft=(cv2.cvtColor(delta,cv2.COLOR_RGB2GRAY)/np.float32(255)).astype(np.float32)
    binary=np.where(soft>=threshold,255,0).astype(np.uint8)
    return soft,binary
