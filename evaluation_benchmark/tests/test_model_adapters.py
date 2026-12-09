import json,tempfile,unittest,types
from pathlib import Path
from unittest.mock import patch
from dfceb.native_detector import NativeDetectorAdapter
from dfceb.intern_decision import InternDecisionAdapter

class Backend:
 metadata={'fixture_only':True}
 def score_raw(self,path):return dict(logits=[0.,1.0986122886681098],p_fake=.75,preprocessing={'fixture_only':True})

class ModelAdapterTests(unittest.TestCase):
 def test_native_model_direction_and_raw_probability_consistency(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'fixture.bin';p.write_bytes(b'fixture_not_model')
   config=dict(checkpoint=str(p),factory='fixture:make',labels=['REAL','FAKE'],temperature=1)
   with patch('dfceb.native_detector.load_factory',return_value=Backend()):
    adapter=NativeDetectorAdapter(config)
   self.assertAlmostEqual(adapter.score(p,{})['score'],.75)
   adapter.backend.score_raw=lambda path:dict(logits=[0.,1.],p_fake=.1)
   with self.assertRaises(ValueError):adapter.score(p,{})
 def test_native_no_logits_or_language_confidence_is_not_score(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'fixture.bin';p.write_bytes(b'x')
   with patch('dfceb.native_detector.load_factory',return_value=Backend()):a=NativeDetectorAdapter(dict(checkpoint=str(p),factory='fixture:make',labels=['FAKE','REAL']))
   a.backend.score_raw=lambda path:dict(confidence=.9,label='FAKE')
   with self.assertRaises(ValueError):a.score(p,{})
 def test_intern_request_never_receives_gt_and_global_schema_required(self):
  c=dict(state='Inspect current image',instructions='Classify its authenticity',criteria={'REAL':'Captured','FAKE':'Manipulated'},global_field='authenticity')
  r=InternDecisionAdapter.make_request(c,'image.png')
  self.assertNotIn('targets',r);self.assertEqual(list(r['questions']),['authenticity']);self.assertNotIn('label',r)
  with self.assertRaises(ValueError):InternDecisionAdapter.make_request(dict(c,criteria={'FAKE':'f'}),'x')
 def test_lora_state_key_mismatch_blocks(self):
  from dfceb.intern_decision import validate_lora_keys
  validate_lora_keys({'a.lora_A.weight','a.lora_B.weight'},{'a.lora_A.weight','a.lora_B.weight'})
  with self.assertRaises(ValueError):validate_lora_keys({'a.lora_A.weight'},{'a.lora_A.weight','a.lora_B.weight'})
