import unittest,tempfile,json
from pathlib import Path
from PIL import Image
from dfceb.io import bind,jsonlout,read
from dfceb.runner import run_predictions
from dfceb.video import decode_selected

class FixtureAdapter:
 def __init__(self):self.calls=0
 def score(self,path,frame):
  self.calls+=1
  if frame['frame_id']=='bad':raise RuntimeError('offline fixture failure')
  return dict(score=.8,preprocessing={'fixture_only':True})

class RunnerTests(unittest.TestCase):
 def test_failures_not_imputed_and_no_overwrite(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);im=p/'a.png';Image.new('RGB',(32,32)).save(im)
   frame=dict(frame_id='bad',relative_path='a.png',root='x',sha256=bind(im)['sha256'])
   row=dict(unit_id='u',dataset='fixture',label='FAKE',group_id='g',status='VALID',frames=[frame])
   jsonlout(p/'units.jsonl',[row]);adapter=FixtureAdapter()
   receipt=run_predictions(p/'units.jsonl',dict(x=str(p)),adapter,p/'out',bootstrap=0)
   self.assertEqual(receipt['attempts'],1);self.assertEqual(receipt['valid_videos'],0)
   self.assertIsNone(json.loads(next((p/'out/video_predictions.jsonl').open()))['score'])
   self.assertEqual(adapter.calls,1)
   with self.assertRaises(FileExistsError):run_predictions(p/'units.jsonl',dict(x=str(p)),adapter,p/'out',bootstrap=0)
 def test_hash_drift_blocks_before_model(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);im=p/'a.png';Image.new('RGB',(32,32)).save(im);binding=bind(im)
   frame=dict(frame_id='0',relative_path='a.png',root='x',sha256='0'*64)
   jsonlout(p/'m.jsonl',[dict(unit_id='u',dataset='fixture',label='REAL',status='VALID',frames=[frame])]);adapter=FixtureAdapter()
   r=run_predictions(p/'m.jsonl',dict(x=str(p)),adapter,p/'out',bootstrap=0)
   self.assertEqual(r['attempts'],0);self.assertEqual(adapter.calls,0)
 def test_shared_reference_reuses_prediction_without_new_attempt(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);im=p/'a.png';Image.new('RGB',(32,32)).save(im)
   frame=dict(frame_id='0',relative_path='a.png',root='x',sha256=bind(im)['sha256'])
   row=dict(unit_id='a',dataset='fixture',label='REAL',group_id='g',status='VALID',frames=[frame])
   jsonlout(p/'m.jsonl',[row,dict(row,unit_id='b')]);adapter=FixtureAdapter()
   r=run_predictions(p/'m.jsonl',dict(x=str(p)),adapter,p/'out',bootstrap=0)
   self.assertEqual(r['attempts'],1);self.assertEqual(r['valid_videos'],2);self.assertEqual(adapter.calls,1)

 def test_raw_video_decoder_fixture(self):
  import cv2,numpy as np
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'synthetic.avi';writer=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),10,(32,32))
   self.assertTrue(writer.isOpened())
   for i in range(5):writer.write(np.full((32,32,3),i*40,np.uint8))
   writer.release();frames,meta=decode_selected(p,3)
   self.assertEqual([r['frame_index'] for r in frames],[0,2,4]);self.assertTrue(meta['video_opened']);self.assertEqual(len(frames),3)

if __name__=='__main__':unittest.main()
