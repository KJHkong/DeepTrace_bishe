import tempfile,json,unittest
from pathlib import Path
from dfceb.extended_membership import build_method_plan

class ExtendedMembershipTests(unittest.TestCase):
 def test_index_reference_pool_pair_filter_and_missing_ids(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'test.json').write_text(json.dumps([['000','001']]))
   index={'m_ff':{'m_Real':{'test':{'000':{},'001':{}}},'m_Fake':{'test':{'000_001':{},'900_901':{}}}}}
   ip=p/'m.json';ip.write_text(json.dumps(index));registry={'methods':[dict(name='MobileSwap',root='df40',relative_prefix='m/ff/frames',index_file=str(ip),index_key='m_ff')]}
   plan,report=build_method_plan(dict(ffpp=str(p)),registry)
   self.assertEqual(len(plan),4);self.assertEqual(report[0]['excluded_non_test_pair_ids'],['900_901'])
   self.assertEqual(sum(r.get('index_member_missing',False) for r in plan),1)
   index['m_ff']['m_Real']['test'].pop('001');ip.write_text(json.dumps(index))
   with self.assertRaises(ValueError):build_method_plan(dict(ffpp=str(p)),registry)
 def test_duplicate_aliases_do_not_create_additional_methods(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'test.json').write_text('[]')
   with self.assertRaises(ValueError):build_method_plan(dict(ffpp=str(p)),{'methods':[dict(name='InSwap'),dict(name='InSwapper')]})
