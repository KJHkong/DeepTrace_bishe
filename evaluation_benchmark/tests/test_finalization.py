import math,unittest
from dfceb.score_semantics import class_probabilities,global_decision
from dfceb.layer_protocol import layer_for,canonical_method
from dfceb.macro import method_macro

class FinalizationTests(unittest.TestCase):
 def test_native_logits_class_direction_and_invalid_outputs(self):
  self.assertAlmostEqual(class_probabilities([0.,math.log(3)],['REAL','FAKE'])['FAKE'],.75)
  self.assertAlmostEqual(class_probabilities([math.log(3),0.],['FAKE','REAL'])['FAKE'],.75)
  for v in [[float('nan'),0],[1],[1,2,3]]:
   with self.assertRaises(ValueError):class_probabilities(v,['REAL','FAKE'])
 def test_global_field_is_not_average_of_regions(self):
  fields=['global_authenticity','region_eye'];logits=[[0,math.log(3)],[100,0]]
  self.assertAlmostEqual(global_decision(fields,logits,'global_authenticity',['REAL','FAKE'])['p_fake'],.75)
  with self.assertRaises(ValueError):global_decision(['region_eye'],[[1,2]],'global_authenticity',['REAL','FAKE'])
 def test_layer_assignment_and_aliases(self):
  self.assertEqual([layer_for({'dataset':x}) for x in ['ffpp_c23','celebdf_v2','dfd_google_local_candidates','dfdc_labeled_test','df40_ff','operational_private']],['L1','L2','L2','L2','L3','L4'])
  self.assertEqual(canonical_method('FaceDan'),'FaceDancer');self.assertEqual(canonical_method('MobSwap'),'MobileSwap');self.assertEqual(canonical_method('InSwap'),'InSwapper')
  with self.assertRaises(ValueError):layer_for({'dataset':'unknown'})
 def test_macro_equal_weights_and_missing_method_not_fabricated(self):
  rows=[]
  for method,fake in [('A',.9),('B',.1)]:
   rows += [dict(unit_id=method+'/r',group_id='r',method=method,label='REAL',score=.5),dict(unit_id=method+'/f',group_id=method+'/f',method=method,label='FAKE',score=fake)]
  m=method_macro(rows,['A','B'],iterations=12)
  self.assertEqual(m['macro_auc'],.5);self.assertEqual(m['logical_real_rows'],2);self.assertEqual(m['unique_real_groups'],1)
  self.assertEqual(m['bootstrap']['resampling'],'one shared group draw across all methods')
  m=method_macro(rows,['A','B','C'],iterations=0)
  self.assertIsNone(m['macro_auc']);self.assertEqual(m['available_method_macro_auc'],.5);self.assertEqual(m['missing_methods'],['C'])
 def test_repeated_method_alias_and_fake_natural_confidence_rejected(self):
  with self.assertRaises(ValueError):method_macro([],['InSwap','InSwapper'],iterations=0)
  with self.assertRaises(ValueError):class_probabilities([.2,.8],['REAL','FAKE'],temperature=0)
