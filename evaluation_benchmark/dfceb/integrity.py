"""Serial read-only image integrity; fixed temporal sampling, no model filtering."""
import csv,hashlib,io,json,os,time
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from .protocol import frame_files,select_indices
from .io import jsonout,jsonlout,bind


def _read_frame(path,frame):
 try:
  with path.open('rb') as source:
   start=os.fstat(source.fileno());raw=source.read();end=os.fstat(source.fileno())
  if start.st_size!=end.st_size or start.st_mtime_ns!=end.st_mtime_ns or len(raw)!=start.st_size:raise ValueError('Media changed during read')
  frame.update(size_bytes=start.st_size,mtime_ns=start.st_mtime_ns)
  frame['sha256']=hashlib.sha256(raw).hexdigest()
  with Image.open(io.BytesIO(raw)) as im:
   im.load()
   if im.width*im.height>25000000 or getattr(im,'n_frames',1)!=1:raise ValueError('Image safety limit')
   rgb=im.convert('RGB');frame.update(status='VALID',width=im.width,height=im.height,format=im.format,mode=im.mode,exif_orientation=int(im.getexif().get(274,1)),pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
  # SHA binds the exact bytes read from one descriptor. Future inference
  # rechecks SHA before opening the image; no repeated cold path-stat required.
 except (OSError,ValueError,Image.DecompressionBombError) as error:frame.update(status='DECODE_ERROR',error_type=type(error).__name__)
 return frame


def audit_release(units,roots,output,maximum=32,workers=1,reuse_progress=None):
 output=Path(output);output.mkdir(parents=True,exist_ok=False)
 cache={}
 records=[];summaries={};started=time.monotonic();unique=0;image_bytes=0;reused=0
 if workers not in [1,2,4,8,16]:raise ValueError('Bounded CPU read worker count must be1,2,4,8,16')
 if reuse_progress:
  with Path(reuse_progress).open() as previous:
   for line in previous:
    try:old=json.loads(line)
    except json.JSONDecodeError:continue
    for frame in old.get('frames',[]):
     if frame.get('status')!='VALID':continue
     path=Path(roots[frame['root']])/frame['relative_path']
     if path.is_file():
      st=path.stat()
      if st.st_size==frame['size_bytes'] and st.st_mtime_ns==frame['mtime_ns']:
       cache.setdefault(str(path.absolute()),(st.st_size,st.st_mtime_ns,dict(frame)));reused+=1
  pass
 pool=ThreadPoolExecutor(max_workers=workers)
 with (output/'units.jsonl').open('x') as stream:
  for i,row in enumerate(units):
   folder=Path(roots[row['root']])/row['relative_path'];entry=dict(row,frames=[],available_frames=0,status='MISSING_MEDIA',source_path=str(folder))
   try:
    files=[] if row.get('index_member_missing') else frame_files(folder);entry['available_frames']=len(files)
    if row.get('index_member_missing'):entry['status']='INDEX_MEMBER_MISSING'
    if files:
     selected=select_indices(len(files),maximum);entry['status']='VALID';entry['selection_indices']=selected
     jobs=[]
     for selected_index in selected:
      path=files[selected_index];resolved=str(path.absolute());found=cache.get(resolved);stat=path.stat() if found else None
      if found and found[0]==stat.st_size and found[1]==stat.st_mtime_ns:jobs.append((selected_index,path,None,dict(found[2])))
      else:
       frame=dict(frame_id=path.stem,relative_path=str(path.relative_to(Path(roots[row['root']]))),root=row['root'],selected_stored_index=selected_index,size_bytes=0,mtime_ns=0,status='DECODE_ERROR')
       jobs.append((selected_index,path,frame,None))
     pending=[j for j in jobs if j[2] is not None]
     loaded=dict(zip([str(j[1]) for j in pending],pool.map(lambda j:_read_frame(j[1],j[2]),pending)))
     for selected_index,path,new,cached in jobs:
      frame=cached if cached is not None else loaded[str(path)]
      if new is not None:
       cache[str(path.absolute())]=(frame['size_bytes'],frame['mtime_ns'],dict(frame));unique+=1;image_bytes+=frame['size_bytes']
      entry['frames'].append(dict(frame,selected_stored_index=selected_index))
     if any(f['status']!='VALID' for f in entry['frames']):entry['status']='DECODE_ERROR'
     entry['short_sequence']=len(files)<maximum
     entry['repeated_content_selected_frames']=len(entry['frames'])-len({f.get('sha256',f['frame_id']) for f in entry['frames']})
     if entry['status']=='VALID':entry['selected_sequence_sha256']=hashlib.sha256('|'.join(f['sha256'] for f in entry['frames']).encode()).hexdigest()
   except (ValueError,OSError) as error:entry.update(status='INPUT_ERROR',error_type=type(error).__name__,error=str(error))
   stream.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+'\n');records.append(entry)
   if (i+1)%50==0 or i+1==len(units):
    pass;print('INTEGRITY',i+1,'/',len(units),'unique_images',unique,'seconds',round(time.monotonic()-started,1),flush=True)
 pool.shutdown()
 keys=sorted({(r['dataset'],r.get('method') if r['dataset']=='df40_ff' else None) for r in records},key=str)
 for dataset,method in keys:
  selected=[r for r in records if r['dataset']==dataset and (method is None or r.get('method')==method)]
  group=dict(planned=len(selected),valid=sum(r['status']=='VALID' for r in selected),labels={},statuses={},selected_frame_count=sum(len(r['frames']) for r in selected),short_sequence_count=sum(r.get('short_sequence',False) for r in selected))
  for label in ['REAL','FAKE']:group['labels'][label]=dict(planned=sum(r['label']==label for r in selected),valid=sum(r['label']==label and r['status']=='VALID' for r in selected))
  for row in selected:group['statuses'][row['status']]=group['statuses'].get(row['status'],0)+1
  summaries[dataset+('/'+method if method else '')]=group
 signatures={}
 for r in records:
  if r.get('selected_sequence_sha256'):signatures.setdefault(r['selected_sequence_sha256'],[]).append(r)
 duplicates=[dict(sequence_sha256=s,units=[dict(unit_id=r['unit_id'],label=r['label'],dataset=r['dataset'],shared_real_id=r.get('shared_real_id')) for r in rr],mixed_labels=len({r['label'] for r in rr})>1) for s,rr in signatures.items() if len(rr)>1]
 jsonout(output/'duplicate_sequences.json',duplicates)
 jsonlout(output/'unavailable_units.jsonl',[dict(unit_id=r['unit_id'],dataset=r['dataset'],label=r['label'],status=r['status'],source_path=r['source_path']) for r in records if r['status']!='VALID'])
 receipt=dict(status='FIXED_FRAME_INTEGRITY_COMPLETE',read_workers=workers,cache_backend='bounded perRun RAM dictionary + durable unitJSONL prefix; no duplicated image payload',reused_verified_prefix_frames=reused,reuse_progress=bind(reuse_progress) if reuse_progress else None,maximum=maximum,planned=len(records),valid=sum(r['status']=='VALID' for r in records),unique_files_read=unique,source_bytes_read=image_bytes,elapsed_seconds=time.monotonic()-started,summaries=summaries,mixed_label_identical_sequence_groups=sum(x['mixed_labels'] for x in duplicates),manifest=bind(output/'units.jsonl'),raw_video_decode_executed=False,media_kind='author_face_frames',independent_authenticity_verified=False)
 jsonout(output/'receipt.json',receipt);return receipt
