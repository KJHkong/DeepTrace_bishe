import tempfile,json,unittest
from pathlib import Path
from dfceb.intern_decision import checkpoint_binding
from dfceb.metrics import classification_metrics
from dfceb.macro import method_macro
from dfceb.integrity import audit_release

class AdditionalInvariantTests(unittest.TestCase):
 def test_checkpoint_identity_binds_index_and_tokenizer_sources(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'w.safetensors').write_bytes(b'fixture_not_real_checkpoint')
   (p/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={'x':'w.safetensors'})))
   first=checkpoint_binding(p)
   self.assertIn('model.safetensors.index.json',first['files'])
   (p/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={'y':'w.safetensors'})))
   self.assertNotEqual(first['identity_sha256'],checkpoint_binding(p)['identity_sha256'])
 def test_macro_does_not_weight_methods_by_fake_population(self):
  rows=[dict(unit_id='ar',group_id='shared',method='A',label='REAL',score=.5),dict(unit_id='af',group_id='a',method='A',label='FAKE',score=.9),dict(unit_id='br',group_id='shared',method='B',label='REAL',score=.5)]
  rows += [dict(unit_id=f'bf{i}',group_id=f'b{i}',method='B',label='FAKE',score=.1) for i in range(50)]
  self.assertEqual(method_macro(rows,['A','B'],0)['macro_auc'],.5)
 def test_missing_publisher_index_does_not_read_arbitrary_images(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)
   row=dict(unit_id='e4s/expected',dataset='df40_ff',method='e4s',label='FAKE',root='x',relative_path='untrusted',index_member_missing=True)
   result=audit_release([row],dict(x=str(p)),p/'out')
   self.assertEqual(result['summaries']['df40_ff/e4s']['statuses'],{'INDEX_MEMBER_MISSING':1})
