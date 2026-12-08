import unittest
from dfceb.duplicates import annotate_equivalence

class DuplicateTests(unittest.TestCase):
 def row(self,name,label='REAL',group=None,method=None,dataset='dfd'):
  return dict(unit_id=name,label=label,group_id=group or name,dataset=dataset,method=method,status='VALID',frames=[dict(width=2,height=2,pixel_sha256='a'*64,sha256='b'*64)])
 def test_known_duplicate_videos_share_cluster_and_unique_diagnostic(self):
  source=[self.row('b'),self.row('a')]
  rows,report=annotate_equivalence(source)
  self.assertEqual(rows[0]['group_id'],rows[1]['group_id'])
  self.assertEqual([r['unit_id'] for r in rows if r['unique_content_representative']],['a'])
  self.assertEqual(source[0]['group_id'],'b');self.assertEqual(report['mixed_label_groups'],0)
 def test_shared_df40_real_is_retained_in_each_method_and_mixed_labels_block(self):
  rows,report=annotate_equivalence([self.row('m1',group='pair',method='A',dataset='df40_ff'),self.row('m2',group='pair',method='B',dataset='df40_ff')])
  self.assertTrue(all(r['unique_content_representative'] for r in rows));self.assertEqual(rows[0]['group_id'],'pair')
  with self.assertRaises(ValueError):annotate_equivalence([self.row('a'),self.row('b','FAKE')])
