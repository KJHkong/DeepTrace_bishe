"""Opt-in observation of native fusion locals; never replace generator arithmetic.

No model imports. A scoped Python trace copies selected arrays at their actual use
sites. Disabled mode leaves trace state, image naming and result metadata alone.
"""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_evidence(folder, generator, arrays, transforms, fake_sha, provenance):
    folder = Path(folder)
    if folder.is_symlink() or any(p.is_symlink() for p in folder.parents):
        raise ValueError('Evidence output cannot follow symlinks')
    # Validate all values before publishing. Keep raw precision and units separate.
    checked = []
    for name, (raw, divisor, coordinate, semantics, participated) in arrays.items():
        if not name.replace('_', '').isalnum():raise ValueError('Unsafe evidence name')
        raw = np.asarray(raw).squeeze()
        if raw.ndim != 2 or raw.size > 25_000_000 or not np.isfinite(raw).all():
            raise ValueError('Invalid native mask')
        score = raw.astype(np.float32) / divisor
        if score.min() < -1e-6 or score.max() > 1+1e-6:raise ValueError('Native mask range invalid')
        checked.append((name,raw.copy(),np.clip(score,0,1),coordinate,semantics,participated,divisor))
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    for name, raw, score, coordinate, semantics, participated, divisor in checked:
        paths = {'mask_raw_path': folder/(name+'_raw.npy'), 'mask_path': folder/(name+'.npy'), 'png_path': folder/(name+'.png')}
        for key, array in [('mask_raw_path',raw),('mask_path',score)]:
            with paths[key].open('xb') as f:np.save(f,array,allow_pickle=False)
        with paths['png_path'].open('xb') as f:Image.fromarray(np.rint(score*255).astype('uint8')).save(f,format='PNG')
        records.append(dict(schema_version='1.0.0',generator=generator,evidence_type=name,mask_semantics=semantics,
            mask_type='soft' if np.any((score>0)&(score<1)) else 'binary',value_range=[0.,1.],observed_range=[float(score.min()),float(score.max())],
            coordinate_space=coordinate,image_width=score.shape[1],image_height=score.shape[0],normalization={'fixed_divisor':divisor,'per_image_stretch':False},
            participated_in_generation=participated, fake_sha256=fake_sha,transform=transforms,modifier={'applied':False,'operations':[]},
            provenance=dict(origin='native',extraction_status='captured_actual_fusion_locals',reconstruction_status='not_required',**provenance),
            quality={'finite':True,'bounded':True,'manual_review':'pending'},strong_gt=False,training_admitted=False,
            **{key:str(p) for key,p in paths.items()},sha256={key:digest(p) for key,p in paths.items()}))
    path=folder/'manifest.json'
    with path.open('x') as f:json.dump({'schema_version':'1.0.0','generator':generator,'fake_sha256':fake_sha,'evidence':records,'transform':transforms,'provenance':provenance},f,indent=2,allow_nan=False)
    return {'status':'EXPORTED','manifest_path':str(path),'manifest_sha256':digest(path),'evidence_count':len(records)}


class NativeCapture:
    def __init__(self,generator,enabled=False):
        self.generator=generator;self.enabled=enabled is True;self.arrays={};self.transforms={};self.errors=[];self.sources={};self.old_trace=None;self.context={};self.max_capture_bytes=128*1024**2;self.trace_installed=False

    def __enter__(self):
        if self.enabled:
            self.old_trace=sys.gettrace()
            if self.old_trace is not None:
                self.errors.append('EXISTING_TRACE_NOT_REPLACED');return self
            try:
                sys.settrace(self._select);self.trace_installed=True
            except Exception:
                self.errors.append('TRACE_INSTALL_UNAVAILABLE')
        return self

    def __exit__(self,*exc):
        if self.trace_installed:sys.settrace(self.old_trace)
        return False

    def _select(self,frame,event,arg):
        if event!='call':return None
        filename=Path(frame.f_code.co_filename).name;name=frame.f_code.co_name
        if (self.generator=='inswapper' and filename=='inswapper.py' and name=='get') or (self.generator=='simswap' and filename=='reverse2original.py' and name in ['postprocess','reverse2wholeimage']):
            return self._observe
        return None

    def _array(self,name,value,divisor,coordinate,semantics,participated=True):
        # Never mutate upstream buffers; tensor conversion reads a detached copy.
        if hasattr(value,'detach'):value=value.detach().cpu().numpy()
        array=np.asarray(value)
        occupied=sum(v[0].nbytes for key,v in self.arrays.items() if key!=name)
        if occupied+array.nbytes>self.max_capture_bytes:raise ValueError('Optional native capture memory bound exceeded')
        self.arrays[name]=(array.copy(),divisor,coordinate,semantics,participated)

    def _observe(self,frame,event,arg):
        try:
            loc=frame.f_locals;name=frame.f_code.co_name;p=Path(frame.f_code.co_filename)
            if event=='line':
                # Capture warped white support before its native threshold/erosion mutates it.
                line=__import__('linecache').getline(str(p),frame.f_lineno).strip()
                if line.startswith('img_white[img_white>20]'):
                    self._array('pasteback_support_raw',loc['img_white'],255.,'original_image','warped_white_crop_geometric_support')
                if self.generator=='inswapper' and line.startswith('IM ='):
                    self._array('generator_crop_difference',loc['fake_diff'],255.,'aligned_crop','diagnostic_crop_RGB_change_NOT_used_in_fusion',False)
            if event!='return':return self._observe
            self.sources[str(p)]=digest(p)
            if self.generator=='inswapper':
                self._array('pasteback_support_final',loc['img_mask'],1.,'original_image','geometric_fusion_support')
                self._array('generator_difference_processed',loc['fake_diff'],1.,'original_image','diagnostic_thresholded_dilated_blurred_change_NOT_used_in_fusion',False)
                self.transforms.update(alignment=np.asarray(loc['M']).tolist(),inverse_affine=np.asarray(loc['IM']).tolist(),crop_size=list(loc['aimg'].shape[1::-1]),original_size=list(loc['target_img'].shape[1::-1]),warp='cv2.warpAffine INTER_LINEAR BORDER_CONSTANT0',erosion_kernel_size=max(loc.get('mask_size',100)//10,10),gaussian_kernel_size=2*max(loc.get('mask_size',100)//20,5)+1)
            elif name=='postprocess':
                self._array('parsing_face_mask',loc['target_mask'][...,0]+loc['target_mask'][...,1],255.,'aligned_crop','native_target_parsing_face_plus_mouth_blend_support')
                self._array('parsing_face_region',loc['target_mask'][...,0],255.,'aligned_crop','native_target_parsing_face_region')
                self._array('parsing_mouth_region',loc['target_mask'][...,1],255.,'aligned_crop','native_target_parsing_mouth_region')
                self._array('soft_eroded_face_mask',loc['soft_face_mask'],1.,'aligned_crop','native_SoftErosion_internal_blend_support')
            elif name=='reverse2wholeimage':
                if len(loc['img_mask_list'])!=1:raise ValueError('Only audited single-face worker supported')
                self._array('pasteback_support_final',loc['img_mask_list'][0],1.,'original_image','geometric_whole_image_fusion_support_before_logo')
                self.transforms.update(alignment=np.asarray(loc['mat']).tolist(),inverse_affine=np.asarray(loc['mat_rev']).tolist(),crop_size=[loc['crop_size']]*2,original_size=list(loc['oriimg'].shape[1::-1]),use_mask=bool(loc['use_mask']),parsing_applied='soft_eroded_face_mask' in self.arrays,parsing_gate_sum_min=5000,parser_input_size=[512,512],soft_erosion={'kernel_size':17,'threshold':.9,'iterations':7},erosion_kernel_size=40,gaussian_kernel_size=41,warp='cv2.warpAffine INTER_LINEAR BORDER_CONSTANT0',logo_applied=not bool(loc['no_simswaplogo']))
                if 'parsing' in loc:self.transforms['parser_labels_shape']=list(loc['parsing'].shape)
                for key in ['parsing','tgt_mask','target_image_parsing','target_image']:
                    if key in loc:
                        array=np.asarray(loc[key])
                        occupied=sum(v[0].nbytes for v in self.arrays.values())+sum(v.nbytes for k,v in self.context.items() if k!=key)
                        if occupied+array.nbytes>self.max_capture_bytes:raise ValueError('Optional native context memory bound exceeded')
                        self.context[key]=array.copy()
        except Exception as e:self.errors.append(type(e).__name__)
        return self._observe

    def finish(self,job,extra=None):
        if not self.enabled:return None
        try:
            if self.errors:raise ValueError('Trace capture incomplete: '+','.join(self.errors))
            if not self.arrays:raise ValueError('No native evidence captured')
            folder=Path(job['output']).parent/'generator_process_evidence'/self.generator
            result=write_evidence(folder,self.generator,self.arrays,self.transforms,digest(job['output']),{'source_code_sha256':self.sources,'exporter_source_sha256':digest(__file__),**(extra or {})})
            if self.context:
                path=folder/'native_context.npz'
                with path.open('xb') as f:np.savez_compressed(f,**self.context)
                self.transforms['native_context']={'path':str(path),'sha256':digest(path),'keys':sorted(self.context),'semantics':'raw parser labels/encoded regions and warped generated composite, not independent ground truth'}
                # Append a separate sidecar; original manifest is never overwritten.
                with (folder/'context_receipt.json').open('x') as f:json.dump(self.transforms['native_context'],f,indent=2)
                result['context_receipt_path']=str(folder/'context_receipt.json')
            return result
        except Exception as e:
            return {'status':'EXPORT_FAILED','error_type':type(e).__name__,'generator_output_preserved':True}
