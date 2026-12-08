"""Portable orchestration around frozen BASS cores. Models are explicit artifacts."""
import time
from pathlib import Path
import numpy as np
from drsf_common.io import read, rows, check, bind, jsonout, jsonlout, npzout, load_rgb, safe_id
from .algorithms.rgb import paired_difference
from .algorithms.ssim import ssim_difference
from .algorithms.dct import dct_difference
from .algorithms.wavelet import subband_difference
from .normalization import fit_positive_scales, normalize
from .geometry import JointTransform, valid_area_pool

CHANNELS = ('rgb','ssim','df2','H1','H3','dct','wavelet_sub2','ssim_boundary','dct_face')


def validate_pairs(records):
    ids=set(); groups={}; image_splits={}
    for row in records:
        safe_id(row['sample_id'])
        if row['sample_id'] in ids: raise ValueError('Duplicate sample ID')
        ids.add(row['sample_id'])
        split=row['split']
        if split not in ['train','validation','test','control']: raise ValueError('Explicit split required')
        group=row.get('group_id')
        if not group: raise ValueError('Known source-connected group_id required; cannot assert identity independence')
        if group in groups and groups[group]!=split: raise ValueError('Source group crosses split')
        groups[group]=split
        for key in ['before_sha256','after_sha256']:
            digest=row[key]
            if digest in image_splits and image_splits[digest]!=split:
                raise ValueError('Exact image/source SHA crosses split')
            image_splits[digest]=split


def read_teacher(row, artifact, shape):
    if artifact.get('after_sha256')!=row['after_sha256'] or artifact.get('coordinate_space')!='after_original_raster':
        raise ValueError('Teacher After SHA/coordinate conflict')
    if artifact.get('semantics')!='continuous_probability' or artifact.get('model_version')!='DefakerOne2_Preview':
        raise ValueError('Exact Preview continuous teacher required, not binary/logits')
    values=np.load(check(artifact['map']),allow_pickle=False)
    if values.dtype!=np.float32 or values.shape!=shape or not np.isfinite(values).all() or values.min()<0 or values.max()>1:
        raise ValueError('Invalid teacher map, no repair/minmax')
    if not artifact.get('checkpoint_sha256'): raise ValueError('Teacher checkpoint identity required')
    return values


def artifact_index(path):
    if path is None:return {}
    data=rows(path); result={}
    for item in data:
        key=item['after_sha256']
        if key in result:raise ValueError('Duplicate model artifact identity')
        result[key]=item
    return result


def generate(manifest, output, df2_artifacts=None, roi_artifacts=None):
    records=rows(manifest);validate_pairs(records)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    teachers=artifact_index(df2_artifacts);priors=artifact_index(roi_artifacts);results=[]
    jsonout(output/'run_config.json',dict(stage='RAW_GENERATION',manifest=bind(manifest),channels=CHANNELS,
             df2_artifacts=bind(df2_artifacts) if df2_artifacts else None,
             roi_artifacts=bind(roi_artifacts) if roi_artifacts else None,pixel_GT=False))
    for row in records:
        began=time.monotonic();sid=safe_id(row['sample_id'])
        for role in ['before','after']:check(dict(path=row[role+'_path'],sha256=row[role+'_sha256']))
        before,after=[load_rgb(row[r+'_path']) for r in ['before','after']]
        valid=np.ones(after.shape[:2],np.float32);geometry=dict(mode='same_native_canvas_no_estimated_registration')
        modifier=((row.get('geometry_context') or {}).get('modifier') or {}).get('tool_name')
        if before.shape!=after.shape or modifier in ['crop_pad','resize_resample']:
            from .recorded_geometry import recorded_geometry
            before,v,geometry=recorded_geometry(before,after,row);valid=(v>0).astype(np.float32)
        maps=dict(rgb=paired_difference(before,after)[0],ssim=ssim_difference(before,after)[0],
                  dct=dct_difference(before,after)[0],wavelet_sub2=subband_difference(before,after,2)[0])
        key=row['after_sha256'];provenance={};missing={}
        if key in teachers:
            d=read_teacher(row,teachers[key],valid.shape);maps.update(df2=d,H1=(.5*maps['ssim']+.5*d).astype(np.float32),H3=np.minimum(maps['ssim'],d))
            provenance['df2']=teachers[key]
        else:
            missing.update({c:'DF2_ARTIFACT_UNAVAILABLE' for c in ['df2','H1','H3']})
        if key in priors:
            p=priors[key]
            if p.get('coordinate_space')!='after_original_raster' or p.get('model_version')!='BiSeNet19' or not p.get('checkpoint_sha256'):
                raise ValueError('Explicit SHA-bound BiSeNet19 ROI provenance required')
            for child,parent,name in [('ssim_boundary','ssim','boundary'),('dct_face','dct','face')]:
                a=np.load(check(p[name]),allow_pickle=False)
                if a.dtype!=np.float32 or a.shape!=valid.shape or not np.isfinite(a).all() or a.min()<0 or a.max()>1:
                    raise ValueError('Invalid ROI')
                maps[child]=(maps[parent]*a).astype(np.float32)
            provenance['roi']=p
        else:missing.update({c:'ROI_ARTIFACT_UNAVAILABLE' for c in ['ssim_boundary','dct_face']})
        arrays={c:np.where(valid>0,a,0).astype(np.float32) for c,a in maps.items()}
        arrays['valid']=valid;arrays['after']=after
        raw=npzout(output/'raw'/f'{sid}.npz',arrays)
        record=dict(row,raw=raw,pair_geometry=geometry,channel_availability={c:c in maps for c in CHANNELS},
                    missing_reasons=missing,model_provenance=provenance,compute_seconds=time.monotonic()-began,pixel_GT=False)
        jsonout(output/'records'/f'{sid}.json',record);results.append(record)
    jsonlout(output/'raw_manifest.jsonl',results)
    jsonout(output/'receipt.json',dict(status='RAW_GENERATION_COMPLETE',N=len(results),complete9=sum(all(r['channel_availability'].values()) for r in results),pixel_GT=False))
    return results


def fit_targets(raw_run, output):
    raw_run,output=Path(raw_run),Path(output).resolve();records=rows(raw_run/'raw_manifest.jsonl');validate_pairs(records)
    output.mkdir(parents=True,exist_ok=False);calibration={}
    for channel in CHANNELS:
        fitting=[]
        for row in records:
            if row['split']!='train' or not row['channel_availability'][channel]:continue
            with np.load(check(row['raw']),allow_pickle=False) as z:
                fitting.append(dict(sample_id=row['sample_id'],split='train',values=z[channel][z['valid']>0]))
        calibration[channel]=fit_positive_scales(fitting)
    config=dict(version='public_train_only_norm_v1',method='saturating',estimator='pooled_positive_p95',
                channels=calibration,input_manifest=bind(raw_run/'raw_manifest.jsonl'),fit_split='train',pixel_GT=False)
    jsonout(output/'normalization.json',config);norm=bind(output/'normalization.json');final=[]
    for row in records:
        with np.load(check(row['raw']),allow_pickle=False) as z:
            transform=JointTransform('letterbox',224);plan=transform.plan(z['valid'].shape)
            image224=transform.canvas(z['after'],plan);available=[];raw_available=[];payload=dict(after_image224=image224)
            for c in CHANNELS:
                present=row['channel_availability'][c];raw_available.append(present)
                calibrated=present and calibration[c]['status']=='CALIBRATED';available.append(calibrated)
                if not present:continue
                rawmap,cv=transform.map(z[c],z['valid'],plan)
                pooled,coverage=valid_area_pool(rawmap,cv,16);payload['raw__'+c]=pooled
                if calibrated:
                    values=normalize(z[c],calibration[c]['pooled_positive_p95'],'saturating')
                    normalized,nv=transform.map(values,z['valid'],plan)
                    payload['sat_pooled__'+c]=valid_area_pool(normalized,nv,16)[0]
            # Coverage is independent of channel presence, including all-empty arrays.
            canvas_valid=transform.canvas(z['valid'],plan)
            payload['valid_patch_coverage']=canvas_valid.reshape(16,14,16,14).mean((1,3)).astype(np.float32)
            payload['channel_available']=np.asarray(available,bool)
            payload['raw_channel_available']=np.asarray(raw_available,bool)
        archive=npzout(output/'patch_targets'/(row['sample_id']+'.npz'),payload)
        final.append(dict(row,spatial_map_paths=dict(patch16=archive),geometry=plan,feature_geometry=plan,
                          channel_availability=dict(zip(CHANNELS,available)),raw_channel_availability=dict(zip(CHANNELS,raw_available)),
                          normalization=norm,normalization_version=config['version'],pixel_GT=False))
    jsonlout(output/'dataset_manifest.jsonl',final)
    jsonout(output/'receipt.json',dict(status='PATCH_TARGETS_COMPLETE',N=len(final),manifest=bind(output/'dataset_manifest.jsonl'),normalization=norm,pixel_GT=False))
    return final
