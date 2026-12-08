"""Fixed Gaussian SSIM core, no per-image MinMax."""
import numpy as np
from skimage.metrics import structural_similarity

DEFAULT_SSIM=dict(win_size=11,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,
                  K1=.01,K2=.03,data_range=255,channel_axis=-1)

def ssim_difference(before,after,params=None):
    settings=dict(DEFAULT_SSIM);settings.update(params or {})
    if set(settings)!=set(DEFAULT_SSIM):raise ValueError('Unknown SSIM setting')
    window=settings['win_size'];sigma=settings['sigma']
    if type(window) is not int or window<3 or window%2!=1 or not np.isfinite(sigma) or sigma<=0:
        raise ValueError('SSIM window/sigma invalid')
    if settings['gaussian_weights'] and window!=2*int(3.5*sigma+.5)+1:
        raise ValueError('Gaussian effective window must agree with configured sigma')
    if settings['data_range']!=255 or settings['channel_axis']!=-1:raise ValueError('V1 SSIM uses RGB uint8 data_range255/channel_axis=-1')
    if before.shape!=after.shape or before.ndim!=3 or before.shape[2]!=3 or min(before.shape[:2])<window:
        raise ValueError('Same native RGB canvas at least SSIM window required')
    if before.dtype!=np.uint8 or after.dtype!=np.uint8:raise ValueError('RGB uint8 required')
    # Official skimage0.20 API: explicit range, RGB channel_axis and full local map.
    # https://scikit-image.org/docs/0.20.x/api/skimage.metrics.html#skimage.metrics.structural_similarity
    _,local=structural_similarity(before,after,full=True,**settings)
    raw=local.mean(axis=-1).astype(np.float32)
    # 1-SSIM may exceed1 where SSIM<0. Saturation is fixed, not per-image minmax.
    return np.clip(1-raw,0,1).astype(np.float32),raw
