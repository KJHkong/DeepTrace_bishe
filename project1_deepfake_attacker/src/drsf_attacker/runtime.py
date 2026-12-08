"""Serial portable task runtime. Reuses native workers and original Gate1."""
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
from PIL import Image
from drsf_common.io import bind,check,jsonout,jsonlout,read,safe_id,write_bytes
from .types import Status
from .gate import decide_gate1

ROOT=Path(__file__).resolve().parents[2]
PARAMETERS={'jpeg_recompress':'JPEGParameters','gaussian_blur':'BlurParameters','color_adjust':'ColorParameters',
            'gaussian_noise':'NoiseParameters','resize_resample':'ResizeParameters','sharpen':'SharpenParameters',
            'crop_pad':'CropPadParameters','pixelate':'PixelateParameters'}
TOOLS={'inswapper':'inswapper','simswap':'simswap','blendface':'blendface','liveportrait_static':'liveportrait'}


def profile(action,level='canonical'):
    if action not in ['mouth_closed_to_open','mouth_open_to_closed','eyes_open_to_closed','frontal_to_left','frontal_to_right']:
        raise ValueError('Outside frozen five actions')
    bank=read(ROOT/'configs/liveportrait_profiles.json')
    selected=next((r for r in bank['entries'] if r['action']==action and r['intensity_level']==level),None)
    if selected is None:raise ValueError('Unknown frozen action/level')
    return dict(selected,bank=bind(ROOT/'configs/liveportrait_profiles.json'))


def apply_modifier(image,tool,parameters):
    if tool not in PARAMETERS:raise ValueError('Unknown fixed modifier')
    from .modifier import parameters as schema
    parsed=getattr(schema,PARAMETERS[tool]).model_validate(parameters)
    module=importlib.import_module('drsf_attacker.modifier.operators.'+tool)
    transformed=module.apply(image.convert('RGB'),parsed,25_000_000)
    encoded=io.BytesIO();transformed.image.save(encoded,format=transformed.format,**transformed.encode_options)
    return encoded.getvalue(),dict(operator=tool,parameters=parsed.model_dump(),input_dimensions=list(image.size),
               output_dimensions=list(transformed.image.size),operator_details=transformed.details,format=transformed.format)


def check_image(path,require_face=False,min_edge=32,face_count=None):
    """Portable observations feed unchanged Gate1; unknown face evidence stays review."""
    required=['artifact_access','artifact_integrity','image_decode','image_safety','dimensions','task_semantics']
    checks=[SimpleNamespace(name=k,required=True,status='passed') for k in required]
    try:
        binding=bind(path)
        with Image.open(path) as im:
            if im.width*im.height>25_000_000 or getattr(im,'n_frames',1)!=1:raise ValueError('Unsafe image')
            im.load();dimensions=list(im.size)
        checks[4].status='passed' if min(dimensions)>=min_edge else 'failed'
    except (OSError,ValueError):
        binding=dict(sha256='UNAVAILABLE');dimensions=None;checks[2].status='failed'
    if require_face:
        checks.append(SimpleNamespace(name='face_presence',required=True,
                       status='unavailable' if face_count is None else 'passed' if face_count>0 else 'failed'))
    validity=all(c.status=='passed' for c in checks)
    artifact=SimpleNamespace(artifact_id='final',sha256=binding['sha256'])
    candidate=SimpleNamespace(candidate_id='candidate',artifact=artifact,mock=False)
    result=SimpleNamespace(assessment_scope='per_image',candidate_id='candidate',artifact_id='final',
              source_sha256=binding['sha256'],mock=False,execution_status=Status.SUCCESS,checks=checks,
              validity_passed=True if validity else None,constraints_passed=True if validity else None)
    decision=decide_gate1('portable',candidate,result)
    return dict(decision=decision.decision,reasons=decision.reasons,dimensions=dimensions,
                face_count=face_count,checks=[vars(c) for c in checks],scope='technical_validity_not_truth_or_action_certification')


def gpu_idle(device):
    if device=='cpu':return
    result=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    matches=[line.split(',')[1].strip() for line in result.splitlines() if line.split(',')[0].strip()==str(device) or line.split(',')[1].strip()==str(device)]
    if len(matches)!=1:raise ValueError('Select exactly one existing GPU')
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if any(line.split(',')[0].strip()==matches[0] for line in active.splitlines()):raise RuntimeError('Selected GPU busy; no process killed')


def run_tasks(tasks,config,output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    jsonout(output/'run_config.json',config);results=[];verified_assets={}
    from .scheduling import ScaleScheduler,SCALE_ACTIONS
    scheduler=ScaleScheduler(config.get('seed',2026102910))
    for task in tasks:
        began=time.monotonic();sid=safe_id(task['task_id']);folder=output/sid;folder.mkdir()
        result=dict(task_id=sid,status='BLOCKED_PRE_SEND',output=None,gate1=None,automatic_retry=False)
        try:
            if not task.get('group_id') or task.get('split') not in ['train','validation','test','control']:
                raise ValueError('Explicit source-connected group_id and split required before dispatch')
            tool=task['tool']
            if tool not in TOOLS:raise ValueError('Tool outside final scope')
            worker=config.get('workers',{}).get(tool)
            if not worker:raise ValueError('Worker not configured')
            inputs={};bindings={}
            expected_roles={'source','target'} if tool!='liveportrait_static' else {'image'}
            if set(task['inputs'])!=expected_roles:raise ValueError('Explicit input roles required')
            for role,value in task['inputs'].items():
                p=Path(value)
                if p.is_symlink() or not p.is_file() or p.stat().st_size>32*1024**2:raise ValueError('Bounded standalone input required')
                binding=bind(p)
                with Image.open(p) as im:
                    if im.width*im.height>25_000_000:raise ValueError('Input too large')
                    im.verify()
                suffix=p.suffix.lower();snapshot=folder/(role+suffix);write_bytes(snapshot,p.read_bytes())
                if bind(snapshot)['sha256']!=binding['sha256']:raise ValueError('Input changed during snapshot')
                inputs[role]=str(snapshot);bindings[role]=binding
            if tool!='liveportrait_static' and bindings['source']['sha256']==bindings['target']['sha256']:
                raise ValueError('Source and Target must differ')
            controls=None
            if tool=='liveportrait_static':
                if task.get('selection_mode','explicit_numeric')=='imported_observations':
                    from .quality import pilot_basic_quality
                    from .source_rules import assess_day10_actions
                    from .types import Observation
                    observation=read(check(task['source_observation']))
                    if observation['data']['source_sha256']!=bindings['image']['sha256'] or observation.get('mock') is not False:
                        raise ValueError('Real source observation SHA mismatch')
                    config_rules=read(ROOT/'configs/source_rules.json');rules=SimpleNamespace(**config_rules)
                    observed=Observation(**observation)
                    decision=assess_day10_actions(observed,config=rules,quality=pilot_basic_quality(Path(inputs['image']).read_bytes(),rules))
                    decision.data['candidate_actions']=[v for v in decision.data['candidate_actions'] if v in SCALE_ACTIONS]
                    controls=scheduler.select(decision)
                    if controls is None:raise ValueError('No supported action from actual observations')
                elif task.get('selection_mode','explicit_numeric')=='explicit_numeric':
                    controls=profile(task['action'],task.get('level','canonical'))
                else:raise ValueError('No NISP bundled; use explicit numeric or real SHA-bound observations')
            device=worker.get('device','cpu')
            if tool!='inswapper' and device=='cpu':raise ValueError('Native generator CUDA required; no silent CPU conversion')
            if tool not in verified_assets:
                manifest_path=worker.get('weight_manifest')
                if not manifest_path:raise ValueError('Explicit SHA-bound weight_manifest required before dispatch')
                asset_records=read(manifest_path).get('assets',[])
                if not asset_records:raise ValueError('Empty weight identity manifest')
                for asset in asset_records:check(asset)
                verified_assets[tool]=dict(manifest=bind(manifest_path),assets=asset_records)
                jsonout(output/(tool+'_weight_identity.json'),verified_assets[tool])
            gpu_idle(device)
            native=folder/'generated.png'
            job=dict(repo=worker['repo'],checkpoint=worker['checkpoint'],dependencies=worker.get('dependencies',{}),inputs=inputs,
                     output=str(native),tool=tool,controls=controls['control_spec'] if controls else None,
                     export_process_evidence=bool(task.get('export_process_evidence',False)))
            jsonout(folder/'job.json',job)
            command=[worker['python'],'-B',str(ROOT.parent/'scripts/generator_worker.py'),'--job',str(folder/'job.json')]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='' if device=='cpu' else str(device),OMP_NUM_THREADS='1',
                     OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            jsonout(folder/'attempt.json',dict(attempt=1,status='DISPATCHED',input_SHA=bindings,tool=tool))
            with (folder/'worker.log').open('x') as log:
                try:execution=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=worker.get('timeout',180))
                except subprocess.TimeoutExpired:
                    result.update(status='UNKNOWN_OUTCOME',failure_reason='WORKER_TIMEOUT_NO_RETRY',elapsed_seconds=time.monotonic()-began);results.append(result);jsonout(folder/'result.json',result);continue
            if not (folder/'worker_result.json').is_file():
                raise RuntimeError('Generator worker failed; inspect isolated worker log')
            info=read(folder/'worker_result.json')
            if info['status']!='SUCCESS':raise RuntimeError(info.get('error_code') or info.get('error') or info.get('error_type','Native worker failed'))
            if execution.returncode!=0:raise RuntimeError('Worker exit code conflicts with saved success')
            final=native;modifier=task.get('modifier');metadata=None
            if modifier:
                with Image.open(native) as im:raw,metadata=apply_modifier(im,modifier['tool_name'],modifier.get('parameters',{}))
                final=folder/('final.jpg' if metadata['format']=='JPEG' else 'final.png');write_bytes(final,raw)
            count=None
            if config.get('face_backend')=='dlib_hog':
                import dlib,numpy as np
                with Image.open(final) as im:count=len(dlib.get_frontal_face_detector()(np.asarray(im.convert('RGB'))))
            gate=check_image(final,require_face=config.get('require_face',True),min_edge=config.get('min_edge',32),face_count=count)
            result.update(status='GENERATED',output=bind(final),generated=bind(native),gate1=gate,input_bindings=bindings,
                          native_metadata=info['metadata'],weight_identity=verified_assets[tool]['manifest'],profile=controls,modifier=metadata,
                          retained=gate['decision']=='passed',detector_executed=False)
            before_role='target' if tool!='liveportrait_static' else 'image'
            pair=dict(sample_id=sid,group_id=task['group_id'],split=task['split'],generator=tool,
                      operation=task.get('action','identity_swap'),before_path=inputs[before_role],after_path=str(final),
                      before_sha256=bind(inputs[before_role])['sha256'],after_sha256=bind(final)['sha256'])
            if metadata and modifier['tool_name'] in ['crop_pad','resize_resample']:
                detail=dict(metadata,input_sha256=bind(native)['sha256'],output_sha256=bind(final)['sha256'])
                jsonout(folder/'modifier_metadata.json',dict(stages=[detail]));jsonout(folder/'geometry_result.json',dict(metadata_path=str(folder/'modifier_metadata.json')))
                pair['geometry_context']=dict(modifier=modifier,generated_artifact=bind(native),generated_sha256=bind(native)['sha256'],raw_result_path=str(folder/'geometry_result.json'))
            result['pair']=pair
        except (ValueError,OSError,RuntimeError,KeyError) as error:
            result.update(status='ERROR' if (folder/'attempt.json').exists() else 'BLOCKED_PRE_SEND',failure_reason=str(error),error_type=type(error).__name__)
        result['elapsed_seconds']=time.monotonic()-began
        jsonout(folder/'result.json',result);results.append(result)
    jsonlout(output/'tasks.jsonl',results)
    jsonlout(output/'pairs.jsonl',[r['pair'] for r in results if r.get('pair') and r.get('retained')])
    jsonout(output/'receipt.json',dict(tasks=len(results),generated=sum(r['status']=='GENERATED' for r in results),
             retained=sum(bool(r.get('retained')) for r in results),detector_executed=False,retries=0))
    return results
