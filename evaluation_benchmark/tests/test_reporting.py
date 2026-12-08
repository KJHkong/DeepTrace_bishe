import tempfile,unittest
from pathlib import Path
from dfceb.reporting import write_scorecard

class ReportingTests(unittest.TestCase):
 def test_missing_and_ratio_metrics_export_without_invented_values(self):
  with tempfile.TemporaryDirectory() as d:
   metrics={'example':dict(planned=10,valid=8,coverage=.8,roc_auc=None,ap=.75,balanced_accuracy=.625,fake_recall=.5,real_fpr=.25,precision=.5,fake_f1=.5,TP=2,TN=3,FP=1,FN=2)}
   write_scorecard(Path(d),metrics)
   text=(Path(d)/'summary.md').read_text()
   self.assertIn('80.00',text);self.assertIn('N/A',text);self.assertIn('2/3/1/2',text)
   import csv
   with (Path(d)/'scorecard.csv').open() as f:row=next(csv.DictReader(f))
   self.assertEqual(row['coverage'],'0.8');self.assertEqual(row['roc_auc'],'')
   with self.assertRaises(FileExistsError):write_scorecard(Path(d),metrics)
