import unittest,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from dfceb.adapters import load_adapter

class AdapterTests(unittest.TestCase):
    def test_real_torchscript_boundary_with_synthetic_cpu_network(self):
        import torch
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);image=root/'image.png';Image.new('RGB',(16,16),(255,255,255)).save(image)
            model=torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,2))
            with torch.no_grad():
                model[2].weight.copy_(torch.tensor([[0.,0.,0.],[1.,1.,1.]]));model[2].bias.zero_()
            checkpoint=root/'fixture.ts';torch.jit.trace(model.eval(),torch.zeros(1,3,16,16)).save(str(checkpoint))
            config=dict(kind='torchscript',checkpoint=str(checkpoint),device='cpu',input_size=16,mean=[0,0,0],std=[1,1,1],output='two_logits',fake_index=1,training_datasets='SYNTHETIC_TEST_ONLY')
            adapter=load_adapter(config);result=adapter.score(image,{})
            self.assertAlmostEqual(result['score'],1/(1+np.exp(-3)),6)
            self.assertEqual(adapter.metadata['trained_on'],'SYNTHETIC_TEST_ONLY')
    def test_no_implicit_mock_or_unknown_model_substitution(self):
        with self.assertRaises(ValueError):load_adapter(dict(kind='unknown'))

if __name__=='__main__':unittest.main()
