import bootstrap
import unittest
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from drsf_attacker.runtime import apply_modifier, check_image, profile, run_tasks


class AttackerPortTests(unittest.TestCase):
    def test_fixed_numeric_profile_preserves_five_actions_and_levels(self):
        p=profile('mouth_closed_to_open','L3')
        self.assertEqual(p['control_spec']['lip_ratio'],.5)
        self.assertEqual(profile('frontal_to_right','L1')['control_spec']['target_yaw_degrees'],-25.)
        with self.assertRaises(ValueError):profile('keep_frontal','canonical')

    def test_modifier_deterministic_and_geometry_recorded(self):
        image=Image.fromarray(np.full((32,40,3),100,np.uint8))
        a,meta=apply_modifier(image,'gaussian_noise',dict(std=1.,seed=42))
        b,_=apply_modifier(image,'gaussian_noise',dict(std=1.,seed=42))
        self.assertEqual(a,b)
        _,meta=apply_modifier(image,'resize_resample',dict(scale=.5,resample='nearest'))
        self.assertEqual(meta['output_dimensions'],[20,16])

    def test_gate_requires_completed_face_evidence_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'image.png';Image.new('RGB',(32,32)).save(path)
            self.assertEqual(check_image(path,require_face=False)['decision'],'passed')
            self.assertEqual(check_image(path,require_face=True)['decision'],'review')

    def test_missing_worker_is_blocked_not_mock_generated(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);p=root/'image.png';Image.new('RGB',(64,64)).save(p)
            result=run_tasks([dict(task_id='fixture',group_id='g',split='train',tool='inswapper',inputs={'source':str(p),'target':str(p)})],
                             dict(workers={}),root/'run')
            self.assertEqual(result[0]['status'],'BLOCKED_PRE_SEND')
            self.assertIsNone(result[0]['output'])
            with self.assertRaises(FileExistsError):run_tasks([],dict(workers={}),root/'run')

    def test_missing_weight_identity_stops_before_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'a.png';b=root/'b.png'
            Image.new('RGB',(64,64),(10,20,30)).save(a);Image.new('RGB',(64,64),(30,20,10)).save(b)
            result=run_tasks([dict(task_id='weights',group_id='g',split='train',tool='inswapper',inputs=dict(source=str(a),target=str(b)))],dict(workers=dict(inswapper=dict(device='cpu'))),root/'run')
            self.assertEqual(result[0]['status'],'BLOCKED_PRE_SEND')
            self.assertIn('weight_manifest',result[0]['failure_reason'])
            self.assertFalse((root/'run/weights/attempt.json').exists())

    def test_missing_source_group_stops_before_any_dispatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            result=run_tasks([dict(task_id='nogroup',tool='inswapper')],dict(workers={}),root/'run')
            self.assertIn('group_id',result[0]['failure_reason'])
            self.assertFalse((root/'run/nogroup/attempt.json').exists())

    def test_native_worker_no_face_reason_is_preserved(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from drsf_common.io import bind,jsonout
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'a.png';b=root/'b.png';Image.new('RGB',(64,64),(1,2,3)).save(a);Image.new('RGB',(64,64),(4,5,6)).save(b)
            weight=root/'offline_fixture.onnx';weight.write_bytes(b'NOT_A_REAL_MODEL');identity=root/'weights.json';jsonout(identity,dict(assets=[bind(weight)]))
            def simulated_failure(command,**kwargs):
                jsonout(root/'run/no_face/worker_result.json',dict(status='ERROR',error_type='ModuleFailure',error_code='no_face',error='no_face'))
                return SimpleNamespace(returncode=1)
            worker=dict(device='cpu',repo=str(root),checkpoint=str(root),python='OFFLINE_MOCK_ONLY',weight_manifest=str(identity))
            with patch('drsf_attacker.runtime.subprocess.run',side_effect=simulated_failure):
                result=run_tasks([dict(task_id='no_face',group_id='g',split='train',tool='inswapper',inputs=dict(source=str(a),target=str(b)))],dict(workers=dict(inswapper=worker)),root/'run')
            self.assertEqual(result[0]['status'],'ERROR');self.assertEqual(result[0]['failure_reason'],'no_face')
            self.assertFalse(result[0].get('retained',False))

if __name__=='__main__':unittest.main()
