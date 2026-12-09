import json,sys,tempfile,unittest
from pathlib import Path
from dfceb.process_adapter import ProcessAdapter

class ProcessAdapterTests(unittest.TestCase):
 def test_real_process_protocol_and_no_gt_payload(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);worker=root/'worker.py'
   worker.write_text("import sys,json\nprint(json.dumps({'status':'READY','metadata':{'fixture_only':True}}),flush=True)\nfor line in sys.stdin:\n r=json.loads(line)\n if r['op']=='CLOSE':break\n assert 'label' not in r\n print(json.dumps({'status':'VALID','result':{'score':.75,'metadata':{'fixture_only':True}}}),flush=True)\n")
   a=ProcessAdapter(dict(command=[sys.executable,'-u',str(worker)],stderr_path=str(root/'stderr.log'),startup_timeout=5,request_timeout=5))
   try:self.assertEqual(a.score(root/'image',{'frame_id':'0','label':'FAKE'})['score'],.75)
   finally:a.close()
 def test_bad_ready_fails_without_dispatch(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);w=root/'bad.py';w.write_text("print('{}',flush=True)")
   with self.assertRaises(RuntimeError):ProcessAdapter(dict(command=[sys.executable,'-u',str(w)],stderr_path=str(root/'stderr.log'),startup_timeout=5))
