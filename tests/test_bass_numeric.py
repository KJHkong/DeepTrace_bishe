import bootstrap
import unittest
import numpy as np
from bass.algorithms.rgb import paired_difference
from bass.algorithms.ssim import ssim_difference
from bass.algorithms.dct import dct_difference
from bass.algorithms.wavelet import subband_difference
from bass.normalization import normalize, fit_positive_scales
from bass.geometry import JointTransform, valid_area_pool


class NumericPortTests(unittest.TestCase):
    def test_rgb_preserves_float_subtraction_and_channel_weighting(self):
        before = np.zeros((16, 16, 3), np.uint8)
        after = before.copy(); after[..., 0] = 255
        soft, binary = paired_difference(before, after)
        np.testing.assert_allclose(soft, .299, atol=1e-6)
        self.assertTrue((binary == 255).all())

    def test_identity_is_zero_for_all_difference_roots(self):
        image = np.random.default_rng(7).integers(0, 256, (24, 32, 3), dtype=np.uint8)
        maps = [paired_difference(image, image)[0], ssim_difference(image, image)[0],
                dct_difference(image, image)[0], subband_difference(image, image, 2)[0]]
        for array in maps:
            np.testing.assert_allclose(array, 0, atol=1e-7)

    def test_native_geometry_mismatch_is_not_auto_registered(self):
        with self.assertRaises(ValueError):
            ssim_difference(np.zeros((24, 24, 3), np.uint8), np.zeros((24, 32, 3), np.uint8))

    def test_normalization_uses_only_train_and_fixed_scale(self):
        rows = [dict(sample_id=str(i), split='train', values=np.full(64, .2, np.float32)) for i in range(5)]
        rows.append(dict(sample_id='heldout', split='test', values=np.ones(2000, np.float32)))
        result = fit_positive_scales(rows)
        self.assertAlmostEqual(result['pooled_positive_p95'], .2)
        np.testing.assert_allclose(normalize(np.array([.2, .6], np.float32), .2, 'saturating'), [.5, .75])

    def test_padding_has_no_supervision_and_partial_area_is_weighted(self):
        image = np.zeros((24, 12, 3), np.uint8)
        transform = JointTransform('letterbox', 224)
        after, soft, valid, plan = transform.apply(image, np.ones((24, 12), np.float32), np.ones((24, 12), np.float32))
        target, coverage = valid_area_pool(soft, valid, 16)
        self.assertEqual(after.shape, (224, 224, 3))
        self.assertTrue((coverage[:, 0] == 0).all())
        np.testing.assert_allclose(target[coverage > 0], 1)


if __name__ == '__main__': unittest.main()
