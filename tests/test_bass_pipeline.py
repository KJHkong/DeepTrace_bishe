import bootstrap
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from drsf_common.io import bind, jsonout, jsonlout, read, rows
from bass.pipeline import generate, fit_targets, CHANNELS


class PortableBASSTests(unittest.TestCase):
    def test_real_file_pipeline_preserves_missing_channels_and_train_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); before = root/'a.png'; after = root/'b.png'
            image = np.full((32, 40, 3), 50, np.uint8); Image.fromarray(image).save(before)
            image[8:24, 12:28] = 150; Image.fromarray(image).save(after)
            pairs = []
            for i, split in enumerate(['train']*5+['validation','test']):
                before,after=root/f'a{i}.png',root/f'b{i}.png'
                image=np.full((32,40,3),50+i,np.uint8);Image.fromarray(image).save(before)
                image[8:24,12:28]=150+i;Image.fromarray(image).save(after)
                pairs.append(dict(sample_id='sample'+str(i),group_id='group'+str(i),split=split,
                                  before_path=str(before),after_path=str(after),before_sha256=bind(before)['sha256'],
                                  after_sha256=bind(after)['sha256'],generator='synthetic_fixture',operation='local_patch'))
            manifest = root/'pairs.jsonl'; jsonlout(manifest, pairs)
            generate(manifest, root/'run')
            records = rows(root/'run/raw_manifest.jsonl')
            self.assertEqual(len(records), 7)
            with np.load(records[0]['raw']['path']) as z:
                self.assertIn('rgb', z.files); self.assertNotIn('df2', z.files)
            fit_targets(root/'run', root/'targets')
            config = read(root/'targets/normalization.json')
            self.assertEqual(config['channels']['rgb']['positive_samples'], 5)
            final = rows(root/'targets/dataset_manifest.jsonl')
            self.assertFalse(final[0]['channel_availability']['df2'])
            with np.load(final[0]['spatial_map_paths']['patch16']['path']) as z:
                self.assertEqual(z['raw__rgb'].shape, (16, 16))
                self.assertNotIn('sat_pooled__df2', z.files)
                self.assertEqual(z['channel_available'].shape, (9,))
            with self.assertRaises(FileExistsError): generate(manifest, root/'run')

    def test_shared_source_group_cannot_cross_splits(self):
        from bass.pipeline import validate_pairs
        base=dict(sample_id='a', group_id='same', split='train', before_sha256='x', after_sha256='y')
        with self.assertRaises(ValueError): validate_pairs([base,dict(base,sample_id='b',split='test')])

    def test_teacher_must_bind_after_sha_and_continuous_semantics(self):
        from bass.pipeline import read_teacher
        row=dict(after_sha256='a'*64)
        with self.assertRaises(ValueError): read_teacher(row,dict(after_sha256='b'*64), (16,16))


if __name__=='__main__': unittest.main()
