"""Recorded modifier geometry, original mathematical implementation."""
import json,math
from pathlib import Path
import numpy as np
from PIL import Image
from drsf_common.io import sha256,load_rgb

KERNELS={'nearest':Image.Resampling.NEAREST,'bilinear':Image.Resampling.BILINEAR,'bicubic':Image.Resampling.BICUBIC,'lanczos':Image.Resampling.LANCZOS}

def walk(data):
    if isinstance(data,dict):
        yield data
        for value in data.values():yield from walk(value)
    elif isinstance(data,list):
        for value in data:yield from walk(value)

def recorded_geometry(before,after,pair):
    ctx=pair.get('geometry_context') or {};modifier=ctx.get('modifier') or {};tool=modifier.get('tool_name');params=modifier.get('parameters',{})
    if tool not in ['resize_resample','crop_pad']:raise ValueError('SIZE_MISMATCH_NO_VERIFIED_TRANSFORM')
    gen=ctx.get('generated_artifact') or {};expected=ctx.get('generated_sha256')
    if not expected or expected!=gen.get('sha256') or sha256(gen['path'])!=expected:raise ValueError('GEOMETRY_UNVERIFIED generated image SHA')
    generated=load_rgb(gen['path'])
    if generated.shape!=before.shape:raise ValueError('GEOMETRY_UNVERIFIED generator original canvas differs from Before')
    raw_path=Path(ctx['raw_result_path']);raw=json.loads(raw_path.read_text());metadata_path=Path(raw['metadata_path'])
    if metadata_path.stat().st_size>16*1024**2:raise ValueError('Oversized geometry provenance')
    data=json.loads(metadata_path.read_text());matches=[d for d in walk(data.get('stages',[])) if d.get('operator')==tool and d.get('input_sha256')==expected and d.get('output_sha256')==pair['after_sha256'] and d.get('parameters')==params]
    if not matches:raise ValueError('GEOMETRY_UNVERIFIED no exact modifier stage/parameter/SHA binding')
    detail=matches[0];h,w=before.shape[:2];valid=np.ones((h,w),np.uint8)*255
    if detail.get('input_dimensions')!=[w,h] or detail.get('output_dimensions')!=[after.shape[1],after.shape[0]]:raise ValueError('GEOMETRY_UNVERIFIED recorded dimensions differ')
    if tool=='resize_resample':
        kernel=params.get('resample');scale=params.get('scale')
        if kernel not in KERNELS or not isinstance(scale,(int,float)) or not math.isfinite(scale) or scale<=0:raise ValueError('GEOMETRY_UNVERIFIED resize parameters')
        size=tuple(max(1,math.floor(d*scale+.5)) for d in (w,h))
        if size!=(after.shape[1],after.shape[0]):raise ValueError('GEOMETRY_UNVERIFIED resize output WH')
        mapped=np.asarray(Image.fromarray(before).resize(size,KERNELS[kernel]));valid=np.ones(mapped.shape[:2],np.uint8)*255;sx,sy=size[0]/w,size[1]/h;matrix=[[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1]]
        interpolation=kernel
    else:
        if not {'crop_box','padding','fill_mode','fill'}<=params.keys():raise ValueError('GEOMETRY_UNVERIFIED crop/pad parameters')
        l,t,r,b=params['crop_box'] or [0,0,w,h];pl,pt,pr,pb=params['padding']
        if not (0<=l<r<=w and 0<=t<b<=h and min(pl,pt,pr,pb)>=0):raise ValueError('GEOMETRY_UNVERIFIED crop/pad bounds')
        size=(r-l+pl+pr,b-t+pt+pb)
        if size!=(after.shape[1],after.shape[0]):raise ValueError('GEOMETRY_UNVERIFIED crop/pad output WH')
        crop=before[t:b,l:r];padding=((pt,pb),(pl,pr),(0,0))
        if params['fill_mode']=='edge':mapped=np.pad(crop,padding,mode='edge')
        elif params['fill_mode']=='constant':
            mapped=np.zeros((size[1],size[0],3),np.uint8);mapped[:]=params['fill'];mapped[pt:pt+b-t,pl:pl+r-l]=crop
        else:raise ValueError('GEOMETRY_UNVERIFIED padding mode')
        valid=np.pad(valid[t:b,l:r],((pt,pb),(pl,pr)),mode='constant');matrix=[[1,0,pl-l],[0,1,pt-t],[0,0,1]];interpolation='crop integer pixels; recorded padding;added padding supervision invalid'
    return mapped,valid,dict(mode='recorded_modifier_geometry',tool=tool,parameters=params,before_original_size=[w,h],mapped_size=list(size),input_to_output_matrix=matrix,
        interpolation=interpolation,metadata_path=str(metadata_path),metadata_sha256=sha256(metadata_path),generated_image_path=gen['path'],generated_image_sha256=expected,
        source_run_id=ctx.get('run_id'),estimated_registration=False,padding_validity='padding excluded from candidate mask')
