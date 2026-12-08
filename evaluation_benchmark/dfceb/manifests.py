"""Author-source membership; root mapping stays outside portable unit IDs."""
import json,re
from pathlib import Path
from .protocol import validate_membership

METHODS=['Deepfakes','Face2Face','FaceSwap','NeuralTextures']
DF40_METHODS={'BlendFace':'blendface','InSwap':'inswap','SimSwap':'simswap'}

def build_membership(roots):
 ff,cdf,dc,df40=[Path(roots[k]) for k in ['ffpp','cdf','dfdc','df40']]
 pairs=json.loads((ff/'test.json').read_text());ids=sorted({v for pair in pairs for v in pair});directions=sorted({a+'_'+b for a,b in pairs}|{b+'_'+a for a,b in pairs});group={v:'ff:'+':'.join(sorted(pair)) for pair in pairs for v in pair}
 units=[];methods=[]
 def unit(dataset,label,name,root,relative,**extra):
  return dict(unit_id=f'{dataset}/{label}/{name}',dataset=dataset,label=label,root=root,relative_path=relative,
              media_kind='author_face_frames',preprocessing_origin='preexisting_processed_faces;upstream_crop_identity_not_fully_reconstructed',canonical_source_id=name,**extra)
 for name in ids:units.append(unit('ffpp_c23','REAL',name,'ffpp',f'original_sequences/youtube/c23/frames/{name}',group_id=group[name],method='youtube',label_source='official FFPP test source ID'))
 for method in METHODS:
  for name in directions:units.append(unit('ffpp_c23','FAKE',method+'/'+name,'ffpp',f'manipulated_sequences/{method}/c23/frames/{name}',group_id=group[name.split('_')[0]],method=method,label_source='official FFPP test pair and method provenance'))
 for line in (cdf/'List_of_testing_videos.txt').read_text().splitlines():
  numeric,relative=line.split();category,video=relative.split('/');name=Path(video).stem
  if numeric not in ['0','1'] or (numeric=='0')!=(category=='Celeb-synthesis'):raise ValueError('CDF numeric/category label conflict')
  units.append(unit('celebdf_v2','REAL' if numeric=='1' else 'FAKE',category+'/'+name,'cdf',f'{category}/frames/{name}',group_id='cdfvideo:'+category+'/'+name,label_source='author List_of_testing_videos:1 REAL,0 FAKE;category cross-check'))
 for label,parent in [('REAL','original_sequences/actors'),('FAKE','manipulated_sequences/DeepFakeDetection')]:
  path=ff/parent/'c23/frames'
  if path.is_dir():
   for child in sorted(path.iterdir()):
    if child.is_dir():units.append(unit('dfd_google_local_candidates',label,child.name,'ffpp',f'{parent}/c23/frames/{child.name}',group_id='dfdvideo:'+child.name,label_source='actors vs DeepFakeDetection release provenance;candidate enumeration not independently certified full publisher list'))
 metadata=json.loads((dc/'metadata.json').read_text())
 for video,row in sorted(metadata.items()):
  fake=row['is_fake']
  if type(fake) not in [bool,int] or fake not in [0,1]:raise ValueError('DFDC is_fake mapping invalid')
  name=Path(video).stem
  units.append(unit('dfdc_labeled_test','FAKE' if fake else 'REAL',name,'dfdc',f'frames/{name}',group_id='dfdcvideo:'+name,label_source='test metadata.json is_fake, NOT Preview inferred from size'))
 for display,folder in DF40_METHODS.items():
  base=df40/'DF40'/folder
  if not base.is_dir():continue
  if (base/folder).is_dir():base=base/folder
  relative=str((base/'ff/frames').relative_to(df40))
  for name in ids:methods.append(unit('df40_ff','REAL',display+'/'+name,'ffpp',f'original_sequences/youtube/c23/frames/{name}',group_id=group[name],domain='ff',method=display,shared_real_id='ffpp/youtube/'+name,label_source='FFPP official test real reference reused per method'))
  for name in directions:methods.append(unit('df40_ff','FAKE',display+'/'+name,'df40',relative+'/'+name,group_id=group[name.split('_')[0]],domain='ff',method=display,label_source='DF40 method/FF-domain directory bound to official FFPP pair'))
 validate_membership(units,'cross_dataset');validate_membership(methods,'cross_method')
 return units,methods
