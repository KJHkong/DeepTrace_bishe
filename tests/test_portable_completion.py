import bootstrap
import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from drsf_common.io import bind,jsonlout,npzout,rows,read
from bass.pipeline import generate,fit_targets,CHANNELS
from bass.delivery import evaluate_references,build_gallery
from deeptrace.training_core import TrainingData

class CompletionTests(unittest.TestCase):
    def test_complete_bank_reference_evaluation_and_gallery(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);pairs=[];teachers=[];rois=[];references=[]
            for i,split in enumerate(['train']*5+['validation','test']):
                a=np.full((32,40,3),50+i,np.uint8);b=a.copy();b[6:26,8:32]=160+i
                before=root/f'a{i}.png';after=root/f'b{i}.png';Image.fromarray(a).save(before);Image.fromarray(b).save(after)
                row=dict(sample_id=f's{i}',group_id=f'g{i}',split=split,generator='synthetic_fixture',before_path=str(before),after_path=str(after),before_sha256=bind(before)['sha256'],after_sha256=bind(after)['sha256'])
                pairs.append(row);value=np.zeros((32,40),np.float32);value[6:26,8:32]=.8
                path=root/f'df{i}.npy';np.save(path,value,allow_pickle=False)
                teachers.append(dict(after_sha256=row['after_sha256'],map=bind(path),coordinate_space='after_original_raster',semantics='continuous_probability',model_version='DefakerOne2_Preview',checkpoint_sha256='a'*64))
                rois.append(dict(after_sha256=row['after_sha256'],face=bind(path),boundary=bind(path),coordinate_space='after_original_raster',model_version='BiSeNet19',checkpoint_sha256='b'*64))
                refs={name:dict(map=bind(path),semantics='continuous_score',positive=bind(path),positive_threshold=.5,checkpoint_sha256='c'*64) for name in ['hifinet','omnifd']}
                references.append(dict(after_sha256=row['after_sha256'],coordinate_space='after_original_raster',models=refs))
            for name,data in [('pairs',pairs),('df2',teachers),('roi',rois),('refs',references)]:jsonlout(root/(name+'.jsonl'),data)
            raw=generate(root/'pairs.jsonl',root/'raw',root/'df2.jsonl',root/'roi.jsonl')
            self.assertTrue(all(all(r['channel_availability'].values()) for r in raw))
            fit_targets(root/'raw',root/'targets')
            report=evaluate_references(root/'raw',root/'refs.jsonl',root/'eval')
            self.assertEqual(report['samples'],7);self.assertEqual(len(report['scorecard']),len(CHANNELS))
            self.assertIsNone(report['D4']);self.assertEqual(report['reference_models'],['hifinet','omnifd'])
            index=build_gallery(root/'raw',root/'gallery');self.assertTrue(index.is_file())
            html=index.read_text();self.assertIn('H3',html);self.assertIn('synthetic_fixture',html)
            self.assertEqual(len(list((root/'gallery/assets').glob('*.png'))),7*11)
            with self.assertRaises(FileExistsError):build_gallery(root/'raw',root/'gallery')
            references[0]['models']['df2']=references[0]['models']['hifinet'];jsonlout(root/'badrefs.jsonl',references)
            with self.assertRaises(ValueError):evaluate_references(root/'raw',root/'badrefs.jsonl',root/'bad_eval')

    def test_raw_availability_does_not_depend_on_norm_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);dataset=[];features=[]
            for i,split in enumerate(['train','validation','test']):
                archive=npzout(root/f't{i}.npz',dict(raw__rgb=np.full((16,16),.3,np.float32),valid_patch_coverage=np.ones((16,16),np.float32)))
                path=root/f'f{i}.npy';np.save(path,np.zeros((1024,16,16),np.float16),allow_pickle=False)
                dataset.append(dict(sample_id=f's{i}',group_id=f'g{i}',before_sha256='b'+str(i)*63,split=split,after_sha256=str(i)*64,feature_geometry={},spatial_map_paths=dict(patch16=archive),channel_availability=dict(rgb=False),raw_channel_availability=dict(rgb=True)))
                features.append(dict(sample_id=f's{i}',image_sha256=str(i)*64,geometry={},feature=bind(path)))
            jsonlout(root/'d.jsonl',dataset);jsonlout(root/'f.jsonl',features)
            data=TrainingData(bind(root/'d.jsonl'),bind(root/'f.jsonl'),['rgb'],'raw')
            self.assertTrue(data.available.all());self.assertAlmostEqual(float(data.targets[0].mean()),.3,6)
            dataset[2]['group_id']=dataset[0]['group_id'];jsonlout(root/'bad_d.jsonl',dataset)
            with self.assertRaises(ValueError):TrainingData(bind(root/'bad_d.jsonl'),bind(root/'f.jsonl'),['rgb'],'raw')

if __name__=='__main__':unittest.main()
