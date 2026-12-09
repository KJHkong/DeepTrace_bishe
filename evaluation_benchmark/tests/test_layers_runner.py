import json,tempfile,unittest
from pathlib import Path
from PIL import Image
from dfceb.io import bind,jsonlout
from dfceb.runner import run_predictions

class LayerRunnerTests(unittest.TestCase):
 def test_layer_mismatch_blocks_before_output_and_shared_macro_is_saved(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);image=p/'a.png';Image.new('RGB',(8,8)).save(image)
   f=dict(frame_id='0',root='x',relative_path='a.png',sha256=bind(image)['sha256'])
   rows=[dict(unit_id='u',dataset='ffpp_c23',label='REAL',status='VALID',frames=[f])]
   jsonlout(p/'m.jsonl',rows)
   class A:
    def score(self,path,frame):return dict(score=.2)
   with self.assertRaises(ValueError):run_predictions(p/'m.jsonl',dict(x=str(p)),A(),p/'bad',bootstrap=0,layer='L2')
   self.assertFalse((p/'bad').exists())
   rows=[dict(rows[0],unit_id='real',dataset='df40_ff',method='InSwap',group_id='shared'),dict(rows[0],unit_id='fake',dataset='df40_ff',method='InSwap',label='FAKE',group_id='f')]
   jsonlout(p/'m2.jsonl',rows)
   run_predictions(p/'m2.jsonl',dict(x=str(p)),A(),p/'ok',bootstrap=0,layer='L3',expected_methods=['InSwapper','UniFace'],purpose='SMOKE_ONLY')
   macro=json.loads((p/'ok/macro_metrics.json').read_text());self.assertIsNone(macro['macro_auc']);self.assertEqual(macro['missing_methods'],['UniFace'])
   self.assertEqual(json.loads((p/'ok/run_config.json').read_text())['purpose'],'SMOKE_ONLY')

 def test_cli_rejects_wrong_layer_before_adapter_loading(self):
  import subprocess,sys
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)
   row=dict(unit_id='u',dataset='operational_private',label='REAL',status='MISSING_MEDIA',frames=[])
   jsonlout(p/'m.jsonl',[row]);(p/'roots.json').write_text('{}');(p/'adapter.json').write_text('{"kind":"unknown"}')
   script=Path(__file__).resolve().parents[1]/'scripts/run_benchmark.py'
   r=subprocess.run([sys.executable,'-B',str(script),'--manifest',str(p/'m.jsonl'),'--roots',str(p/'roots.json'),'--adapter',str(p/'adapter.json'),'--output',str(p/'out'),'--layer','L1'],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0);self.assertIn('Declared layer/membership mismatch',r.stderr);self.assertFalse((p/'out').exists())
