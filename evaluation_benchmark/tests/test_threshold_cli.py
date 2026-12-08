import unittest,tempfile,json
from pathlib import Path
from dfceb.thresholds import resolve_threshold
from dfceb.io import bind

class ThresholdTests(unittest.TestCase):
    def test_custom_threshold_needs_bound_independent_calibration(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);manifest=p/'test.jsonl';manifest.write_text('{}\n')
            self.assertEqual(resolve_threshold(.5,None,manifest)['threshold'],.5)
            with self.assertRaises(ValueError):resolve_threshold(.4,None,manifest)
            receipt=p/'calibration.json';receipt.write_text(json.dumps(dict(threshold=.7,test_used=False,test_membership=bind(manifest),calibration_manifest=dict(path='calibration.jsonl',sha256='a'*64))))
            self.assertEqual(resolve_threshold(.5,receipt,manifest)['threshold'],.7)
            manifest.write_text('{"changed":true}\n')
            with self.assertRaises(ValueError):resolve_threshold(.5,receipt,manifest)

if __name__=='__main__':unittest.main()
