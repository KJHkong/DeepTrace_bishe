import unittest,tempfile,json
from pathlib import Path
from PIL import Image
from dfceb.integrity import audit_release
from dfceb.io import rows

class IntegrityTests(unittest.TestCase):
 def test_missing_and_corrupt_frames_remain_in_planned_membership(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'ok').mkdir();(p/'bad').mkdir()
   Image.new('RGB',(16,16),(1,2,3)).save(p/'ok/0.png');(p/'bad/0.png').write_bytes(b'NOT_AN_IMAGE')
   units=[dict(unit_id=x,dataset='fixture',label='REAL',root='r',relative_path=x) for x in ['ok','bad','missing']]
   r=audit_release(units,dict(r=str(p)),p/'out',32)
   self.assertEqual(r['planned'],3);self.assertEqual(r['valid'],1)
   self.assertEqual([r['status'] for r in rows(p/'out/units.jsonl')],['VALID','DECODE_ERROR','MISSING_MEDIA'])
   self.assertFalse(r['raw_video_decode_executed'])
 def test_shared_real_reference_uses_one_integrity_read(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'ok').mkdir();Image.new('RGB',(16,16)).save(p/'ok/0.png')
   u=dict(unit_id='a',dataset='fixture',label='REAL',root='r',relative_path='ok')
   r=audit_release([u,dict(u,unit_id='b')],dict(r=str(p)),p/'out',32)
   self.assertEqual(r['unique_files_read'],1);self.assertEqual(r['valid'],2)

 def test_four_read_workers_and_bound_prefix_reuse(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'ok').mkdir();Image.new('RGB',(16,16),(1,2,3)).save(p/'ok/0.png')
   u=dict(unit_id='a',dataset='fixture',label='REAL',root='r',relative_path='ok')
   a=audit_release([u],dict(r=str(p)),p/'first',32)
   b=audit_release([u],dict(r=str(p)),p/'second',32,workers=4,reuse_progress=p/'first/units.jsonl')
   self.assertEqual(b['unique_files_read'],0);self.assertEqual(b['reused_verified_prefix_frames'],1)
   Image.new('RGB',(16,16),(10,20,30)).save(p/'ok/0.png')
   c=audit_release([u],dict(r=str(p)),p/'third',32,workers=4,reuse_progress=p/'first/units.jsonl')
   self.assertEqual(c['unique_files_read'],1)

if __name__=='__main__':unittest.main()
