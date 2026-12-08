import unittest,tempfile,json
from pathlib import Path
from PIL import Image
from dfceb.io import resolve_media
from dfceb.protocol import validate_membership,validate_integrity_manifest
from dfceb.metrics import classification_metrics,calibrate_fpr

class ValidationTests(unittest.TestCase):
    def test_media_must_stay_inside_selected_root(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'root';root.mkdir();outside=Path(d)/'secret.txt';outside.write_text('fixture')
            with self.assertRaises(ValueError):resolve_media({'r':str(root)},'r','../secret.txt')
            with self.assertRaises(ValueError):resolve_media({'r':str(root)},'r',str(outside))
            (root/'escape').symlink_to(outside)
            with self.assertRaises(ValueError):resolve_media({'r':str(root)},'r','escape')
            (root/'image.png').write_bytes(b'fixture')
            self.assertEqual(resolve_media({'r':str(root)},'r','image.png'),root/'image.png')
    def test_integrity_manifest_identity_and_duplicate_frames(self):
        frame=dict(frame_id='0',root='r',relative_path='0.png',sha256='a'*64)
        unit=dict(unit_id='a',dataset='fixture',label='REAL',status='VALID',frames=[frame])
        validate_integrity_manifest([unit])
        with self.assertRaises(ValueError):validate_integrity_manifest([unit,unit])
        with self.assertRaises(ValueError):validate_integrity_manifest([dict(unit,frames=[frame,frame])])
        with self.assertRaises(ValueError):validate_integrity_manifest([dict(unit,status='VALID',frames=[])])
    def test_coverage_discloses_class_specific_failures(self):
        r=classification_metrics(['REAL','REAL','FAKE'],[.1,None,.9],planned=3)
        self.assertEqual(r['class_counts']['REAL'],dict(planned=2,valid=1,failed=1))
        self.assertEqual(r['class_counts']['FAKE'],dict(planned=1,valid=1,failed=0))
    def test_missing_real_calibration_score_is_rejected(self):
        with self.assertRaises(ValueError):calibrate_fpr([dict(unit_id='r',label='REAL',score=None)],.01)

if __name__=='__main__':unittest.main()
