import numpy as np

def check_pair(before,after):
    if (not isinstance(before,np.ndarray) or not isinstance(after,np.ndarray)
            or before.dtype!=np.uint8 or after.dtype!=np.uint8 or before.ndim!=3
            or before.shape!=after.shape or before.shape[2]!=3):
        raise ValueError('Equal-grid uint8 RGB pair required; no implicit alignment')
