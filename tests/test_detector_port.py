import bootstrap
import unittest
import numpy as np
import torch
from deeptrace.models import LocalizationHead,MultiHead
from deeptrace.losses import response_loss
from deeptrace.spatial_metrics import spatial_metrics
from deeptrace.classification_metrics import binary_metrics


class DetectorPortTests(unittest.TestCase):
    def test_head_and_loss_cpu_gradients_mask_missing(self):
        torch.set_num_threads(1)
        model=MultiHead(5)
        x=torch.zeros((2,1024,16,16))
        logits=model(x);target=torch.zeros_like(logits);valid=torch.ones((2,1,16,16));av=torch.ones((2,5),dtype=torch.bool);av[:,4]=False
        loss=response_loss(logits,target,valid,av,[1]*5,mode='huber',thresholds=[.5]*5)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue((model.heads[4].weight.grad==0).all())
        self.assertEqual(LocalizationHead()(x).shape,(2,1,16,16))

    def test_empty_masks_and_constant_pearson_remain_undefined(self):
        z=np.zeros((16,16));v=np.ones_like(z)
        m=spatial_metrics(z,z,v,target_threshold=.5,target_semantics='normalized_response')
        self.assertIsNone(m['iou']);self.assertIsNone(m['mask_f1']);self.assertIsNone(m['pearson'])

    def test_FAKE_positive_and_missing_coverage(self):
        m=binary_metrics(['FAKE','REAL','REAL','FAKE'],[.9,.1,.8,None],4)
        self.assertEqual((m['TP'],m['TN'],m['FP'],m['FN']),(1,1,1,0))
        self.assertEqual(m['coverage'],.75)

    def test_finite_target_gate_does_not_sanitize_nan(self):
        with self.assertRaises(ValueError):
            response_loss(torch.zeros(1,1,16,16),torch.full((1,1,16,16),float('nan')),torch.ones(1,1,16,16),
                          torch.ones(1,1,dtype=torch.bool),[1],mode='huber',thresholds=[.5])


if __name__=='__main__':unittest.main()
