import bootstrap
import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from drsf_common.io import jsonlout,bind,npzout,read
from deeptrace.runner import train,validate_config


class TrainingRunnerTests(unittest.TestCase):
    def test_one_epoch_cpu_synthetic_cache_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);dataset=[];features=[]
            geometry=dict(profile='whole_image_letterbox224_v1',input_hw=[32,32],output_hw=[224,224])
            for i,split in enumerate(['train','train','validation','test']):
                target=np.full((16,16),.1+i*.01,np.float32)
                archive=npzout(root/f'target{i}.npz',dict(raw__rgb=target,sat_pooled__rgb=target,
                               valid_patch_coverage=np.ones((16,16),np.float32)))
                array=np.full((1024,16,16),i/100,np.float16);path=root/f'feature{i}.npy';np.save(path,array,allow_pickle=False)
                row=dict(sample_id=f's{i}',group_id=f'g{i}',before_sha256='b'+str(i)*63,split=split,after_sha256=str(i)*64,feature_geometry=geometry,
                         spatial_map_paths=dict(patch16=archive),channel_availability=dict(rgb=True))
                dataset.append(row);features.append(dict(sample_id=row['sample_id'],image_sha256=row['after_sha256'],geometry=geometry,feature=bind(path)))
            jsonlout(root/'dataset.jsonl',dataset);jsonlout(root/'features.jsonl',features)
            config=dict(dataset_manifest=str(root/'dataset.jsonl'),feature_manifest=str(root/'features.jsonl'),
                        channels=['rgb'],variant='raw',loss='huber',channel_weights=[1.],seed=1202,
                        epochs=1,batch_size=2,learning_rate=.0001,device='cpu')
            receipt=train(config,root/'run')
            self.assertEqual(receipt['updates'],1)
            self.assertEqual(receipt['split_counts'],dict(train=2,validation=1,test=1))
            self.assertFalse(receipt['base_weights_loaded'])
            self.assertEqual(len(read(root/'run/metrics.json')['results']),6)
            with self.assertRaises(FileExistsError):train(config,root/'run')


if __name__=='__main__':unittest.main()
