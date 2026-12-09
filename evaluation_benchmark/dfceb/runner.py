"""Generic serial prediction boundary; each selected frame at most once per Run."""
import collections,csv,math,time
from pathlib import Path
from .io import rows,sha256,bind,jsonout,jsonlout,resolve_media
from .protocol import aggregate_video,validate_integrity_manifest
from .metrics import classification_metrics,cluster_intervals,roc_tpr_at_fpr
from .reporting import write_scorecard
from .layer_protocol import layer_for
from .macro import method_macro


def csvout(path,records):
 keys=list(dict.fromkeys(k for row in records for k in row)) or ['unit_id','frame_id','status','score','error_type']
 with Path(path).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for row in records:w.writerow({k:row.get(k) for k in keys})


def run_predictions(manifest,roots,adapter,output,bootstrap=2000,threshold=.5,threshold_provenance=None,protocol_binding=None,layer=None,expected_methods=None,purpose="EVALUATION"):
 units=rows(manifest);validate_integrity_manifest(units)
 if not units:raise ValueError('Nonempty evaluation membership required')
 if layer is not None and (layer not in ['L1','L2','L3','L4'] or any(layer_for(u)!=layer for u in units)):raise ValueError('Declared layer/membership mismatch')
 if expected_methods is not None and any(u['dataset']!='df40_ff' for u in units):raise ValueError('Method macro requires a separate DF40 population')
 out=Path(output);out.mkdir(parents=True,exist_ok=False);predictions=[];videos=[];attempts=0;score_cache={};reused=0
 jsonout(out/'run_config.json',dict(code={p.name:bind(p) for p in sorted(Path(__file__).parent.glob('*.py'))},protocol=protocol_binding,threshold_provenance=threshold_provenance or {'source':'CALLER_DECLARED_NOT_INDEPENDENTLY_CERTIFIED'},manifest=bind(manifest),roots=roots,adapter_type=type(adapter).__name__,adapter_metadata=getattr(adapter,'metadata',{}),bootstrap=bootstrap,threshold=threshold,automatic_retries=0,layer=layer,purpose=purpose,expected_methods=expected_methods))
 for index,unit in enumerate(units):
  frames=[]
  for frame in unit['frames'] if unit['status']=='VALID' else []:
   record=dict(unit_id=unit['unit_id'],dataset=unit['dataset'],method=unit.get('method'),frame_id=frame['frame_id'],image_sha256=frame['sha256'],label=unit['label'],status='ERROR',score=None)
   begin=time.monotonic()
   try:
    path=resolve_media(roots,frame['root'],frame['relative_path'])
    if sha256(path)!=frame['sha256']:raise ValueError('SHA drift before model; not sent')
    if frame['sha256'] in score_cache:
     cached=score_cache[frame['sha256']];record.update({k:v for k,v in cached.items() if k not in ['unit_id','dataset','method','frame_id','label','latency_ms']});record['reused_image_prediction']=True;reused+=1
     record['latency_ms']=(time.monotonic()-begin)*1000;frames.append(record);predictions.append(record)
     jsonout(out/'frame_records'/f'{index:06d}_{len(frames)-1:02d}.json',record);continue
    attempts+=1;jsonout(out/'attempts'/f'{index:06d}_{len(frames):02d}.json',dict(unit_id=unit['unit_id'],frame_id=frame['frame_id'],attempt=1,status='DISPATCHED',image_sha256=frame['sha256']))
    value=adapter.score(path,frame);score=value['score']
    if isinstance(score,bool) or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
     record.update(status='INVALID',error_type='INVALID_SCORE')
    else:record.update(status='VALID',score=float(score),preprocessing=value.get('preprocessing'),model_response=value.get('metadata'))
   except TimeoutError:record.update(status='UNKNOWN_OUTCOME',error_type='TIMEOUT_NO_RETRY')
   except Exception as error:record.update(error_type=type(error).__name__,error=str(error))
   if (out/'attempts'/f'{index:06d}_{len(frames):02d}.json').exists():score_cache[frame['sha256']]=dict(record)
   record['latency_ms']=(time.monotonic()-begin)*1000;frames.append(record);predictions.append(record)
   jsonout(out/'frame_records'/f'{index:06d}_{len(frames)-1:02d}.json',record)
  result=aggregate_video(frames,len(unit['frames']))
  videos.append(dict(unit_id=unit['unit_id'],dataset=unit['dataset'],method=unit.get('method'),label=unit['label'],group_id=unit.get('group_id',unit['unit_id']),source_status=unit['status'],**result))
 jsonlout(out/'frame_predictions.jsonl',predictions);jsonlout(out/'video_predictions.jsonl',videos)
 csvout(out/'frame_predictions.csv',predictions);csvout(out/'video_predictions.csv',videos)
 metrics={}
 keys=sorted({(u['dataset'],u.get('method') if u['dataset']=='df40_ff' else None) for u in units},key=str)
 for dataset,method in keys:
  chosen=[r for r in videos if r['dataset']==dataset and (method is None or r.get('method')==method)]
  labels=[r['label'] for r in chosen];scores=[r['score'] for r in chosen];valid=[r for r in chosen if r['score'] is not None]
  result=classification_metrics(labels,scores,len(chosen),threshold)
  result['ROC_TPR_at_FPR']={str(v):roc_tpr_at_fpr([r['label'] for r in valid],[r['score'] for r in valid],v) for v in [.01,.001]}
  if bootstrap:result['CI']=cluster_intervals(chosen,bootstrap)
  metrics[dataset+('/'+method if method else '')]=result
 if expected_methods is not None:jsonout(out/'macro_metrics.json',method_macro(videos,expected_methods,bootstrap))
 jsonout(out/'metrics.json',metrics)
 write_scorecard(out,metrics)
 csvout(out/'invalid_predictions.csv',[r for r in predictions if r['status']!='VALID'])
 jsonout(out/'receipt.json',dict(planned_videos=len(videos),valid_videos=sum(v['status']=='VALID' for v in videos),attempts=attempts,reused_predictions=reused,score_cache_policy='same imageSHA, one fixed deterministic image-classifier adapter perRun; failures/unknown retained,no retry',frame_statuses=dict(collections.Counter(r['status'] for r in predictions)),no_auto_retries=True))
 return __import__('json').loads((out/'receipt.json').read_text())
