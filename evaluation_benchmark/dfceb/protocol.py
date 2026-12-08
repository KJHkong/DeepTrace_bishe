import math,re,os
from pathlib import Path

def select_indices(total,maximum=32):
 if type(total) is not int or type(maximum) is not int or total<0 or maximum<1:raise ValueError('Nonnegative integer length and positive maximum required')
 if total<=maximum:return list(range(total))
 if maximum==1:return [total//2]
 return [i*(total-1)//(maximum-1) for i in range(maximum)]

def frame_files(folder):
 folder=Path(folder)
 if not folder.is_dir():return []
 records=[];seen=set()
 # DirEntry.is_file can reuse directory metadata, avoiding one stat per frame.
 # https://docs.python.org/3/library/os.html#os.scandir
 for entry in os.scandir(folder):
  p=Path(entry.path)
  if p.suffix.lower() not in ['.png','.jpg','.jpeg','.bmp','.webp'] or not entry.is_file():continue
  if not re.fullmatch(r'\d+',p.stem):raise ValueError('Numeric temporal frame IDs required; do not invent order')
  index=int(p.stem)
  if index in seen:raise ValueError('Duplicate temporal frame index')
  seen.add(index);records.append((index,p))
 return [p for _,p in sorted(records)]

def validate_membership(units,track):
 seen=set()
 for row in units:
  key=row['unit_id']
  if key in seen:raise ValueError('Duplicate unit membership')
  seen.add(key)
  if row['label'] not in ['REAL','FAKE']:raise ValueError('Unknown binary label mapping')
  if track=='cross_method' and row.get('domain')!='ff':raise ValueError('Cross-method protocol must use FF domain')

def aggregate_video(frames,planned_frames):
 if type(planned_frames) is not int or planned_frames<0:raise ValueError('Explicit planned selected-frame count required')
 if len({r['frame_id'] for r in frames})!=len(frames) or len(frames)>planned_frames:raise ValueError('Duplicate/extra frame predictions')
 good=[]
 for row in frames:
  if row['status']=='VALID':
   value=row.get('score')
   if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid continuous FAKE score')
   good.append(value)
 complete=planned_frames>0 and len(good)==len(frames)==planned_frames
 return dict(status='VALID' if complete else 'INCOMPLETE',score=sum(good)/len(good) if complete else None,
             planned_frames=planned_frames,valid_frames=len(good),partial_average_used=False)

def validate_integrity_manifest(units):
    """Reject ambiguous unit identities before dispatching a real model."""
    seen=set()
    for unit in units:
        if unit['unit_id'] in seen:raise ValueError('Duplicate unit identity')
        seen.add(unit['unit_id'])
        if unit['label'] not in ['REAL','FAKE']:raise ValueError('Unknown GT')
        frames=unit.get('frames')
        if not isinstance(frames,list):raise ValueError('Explicit selected frame list required')
        if unit['status']=='VALID' and not frames:raise ValueError('Valid unit has no selected frames')
        if len({f['frame_id'] for f in frames})!=len(frames):raise ValueError('Duplicate selected frame identity')
        for frame in frames if unit['status']=='VALID' else []:
            if not re.fullmatch('[a-f0-9]{64}',frame['sha256']):raise ValueError('SHA256 frame binding required')
