def pilot_basic_quality(data, config):
    """Reuse Examiner's descriptive pixel math, independent Pilot guard only."""
    from io import BytesIO
    import numpy as np
    from PIL import Image,ImageOps
    with Image.open(BytesIO(data)) as image:
        image=ImageOps.exif_transpose(image).convert('RGB')
        width,height=image.size
        image.thumbnail((512,512),Image.Resampling.LANCZOS)
        gray=np.asarray(image.convert('L'),dtype=np.float64)
    lap=gray[:-2,1:-1]+gray[2:,1:-1]+gray[1:-1,:-2]+gray[1:-1,2:]-4*gray[1:-1,1:-1]
    metrics=dict(width=width,height=height,brightness_mean=float(gray.mean()),contrast_std=float(gray.std()),laplacian_variance=float(lap.var()))
    reasons=[]
    if min(width,height)<config.min_edge:reasons.append('source_too_small_for_pilot')
    if not config.brightness_min<=metrics['brightness_mean']<=config.brightness_max:reasons.append('extreme_brightness')
    if metrics['contrast_std']<config.contrast_min:reasons.append('low_contrast')
    if metrics['laplacian_variance']<config.laplacian_min:reasons.append('severely_low_detail')
    return dict(status='review' if reasons else 'pilot_basic_checks_passed',reasons=reasons,metrics=metrics,
                occlusion='not_automatically_verified',semantic_quality='not_evaluated',scope=config.scope)
