import unittest,tempfile,json
from pathlib import Path
import numpy as np
from PIL import Image
from dfceb.protocol import select_indices,frame_files,aggregate_video,validate_membership
from dfceb.metrics import classification_metrics,cluster_intervals,calibrate_fpr,roc_tpr_at_fpr
from dfceb.manifests import build_membership

class ProtocolTests(unittest.TestCase):
    def test_uniform_sampling_endpoints_no_padding(self):
        self.assertEqual(select_indices(3,32),[0,1,2]);self.assertEqual(select_indices(0,32),[])
        self.assertEqual(select_indices(100,4),[0,33,66,99])
        self.assertEqual(len(set(select_indices(33,32))),32)
    def test_invalid_sampling_rejected(self):
        for n,k in [(-1,32),(10,0),(1.5,4),(True,4)]:
            with self.assertRaises(ValueError):select_indices(n,k)
    def test_temporal_numeric_sort_and_duplicate_index(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            for n in ['10.png','2.png','000.png']:Image.new('RGB',(8,8)).save(p/n)
            self.assertEqual([x.name for x in frame_files(p)],['000.png','2.png','10.png'])
            Image.new('RGB',(8,8)).save(p/'0.jpg')
            with self.assertRaises(ValueError):frame_files(p)
    def test_no_partial_score_or_duplicate_frame(self):
        frames=[dict(frame_id='0',status='VALID',score=.1),dict(frame_id='1',status='ERROR',score=None)]
        self.assertIsNone(aggregate_video(frames,2)['score'])
        self.assertEqual(aggregate_video([dict(frame_id='0',status='VALID',score=.1)],1)['score'],.1)
        with self.assertRaises(ValueError):aggregate_video([frames[0],frames[0]],2)
        with self.assertRaises(ValueError):aggregate_video([dict(frame_id='0',status='VALID',score=float('nan'))],1)
    def test_FAKE_positive_and_planned_coverage(self):
        m=classification_metrics(['FAKE','REAL','REAL','FAKE'],[.9,.8,.1,.4],planned=5)
        self.assertEqual([m[x] for x in ['TP','TN','FP','FN']],[1,1,1,1]);self.assertAlmostEqual(m['coverage'],.8)
        self.assertAlmostEqual(m['balanced_accuracy'],.5);self.assertAlmostEqual(m['roc_auc'],.75)
    def test_single_class_and_unknown_scores_not_imputed(self):
        m=classification_metrics(['FAKE','REAL'],[None,.1],planned=2)
        self.assertIsNone(m['roc_auc']);self.assertIsNone(m['balanced_accuracy']);self.assertIsNone(m['ap'])
        self.assertEqual(m['coverage'],.5)
        with self.assertRaises(ValueError):classification_metrics(['FAKE'],[True],planned=1)
    def test_fixed_calibration_disjoint_and_conservative_ties(self):
        rows=[dict(unit_id=str(i),label='REAL',score=x) for i,x in enumerate([.1,.2,.3,.3])]
        c=calibrate_fpr(rows,.25,test_ids={'test'})
        self.assertGreater(c['threshold'],.3);self.assertEqual(c['calibration_FPR'],0.)
        with self.assertRaises(ValueError):calibrate_fpr(rows,.25,test_ids={'0'})
    def test_unknown_calibration_label_is_not_silently_ignored(self):
        rows=[dict(unit_id='r',label='REAL',score=.1),dict(unit_id='x',label='UNKNOWN',score=.2)]
        with self.assertRaises(ValueError):calibrate_fpr(rows,.01)

    def test_roc_operating_point_is_diagnostic_not_calibration(self):
        r=roc_tpr_at_fpr(['REAL','REAL','FAKE','FAKE'],[.1,.2,.8,.9],.01)
        self.assertEqual(r['TPR'],1.);self.assertEqual(r['threshold_use'],'TEST_ROC_DIAGNOSTIC_NOT_DEPLOYMENT_CALIBRATION')
    def test_bootstrap_groups_not_frames(self):
        r=[dict(unit_id=str(i),group_id=str(i//2),label='REAL' if i%2==0 else 'FAKE',score=.1 if i%2==0 else .9) for i in range(8)]
        ci=cluster_intervals(r,iterations=30,seed=3)
        self.assertEqual(ci['resampling_unit'],'group_id');self.assertEqual(ci['groups'],4)
        self.assertEqual(ci['roc_auc_95'],[1.,1.])
    def test_one_cluster_does_not_claim_zero_width_confidence(self):
        rows=[dict(unit_id='a',group_id='same',label='REAL',score=.1),dict(unit_id='b',group_id='same',label='FAKE',score=.9)]
        self.assertIsNone(cluster_intervals(rows,iterations=10)['roc_auc_95'])

    def test_duplicate_units_and_wrong_domain_blocked(self):
        r=dict(unit_id='a',dataset='df40_ff',label='FAKE',domain='ff',method='BlendFace')
        with self.assertRaises(ValueError):validate_membership([r,r],'cross_method')
        with self.assertRaises(ValueError):validate_membership([dict(r,domain='cdf')],'cross_method')

class MembershipTests(unittest.TestCase):
    def test_official_ffpp_cdf_and_dfdc_mapping(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);ff=r/'ff';cdf=r/'cdf';dc=r/'dc';df40=r/'df40';ff.mkdir();cdf.mkdir();dc.mkdir();df40.mkdir()
            (ff/'test.json').write_text(json.dumps([['001','002']]))
            (cdf/'List_of_testing_videos.txt').write_text('1 Celeb-real/id0_1.mp4\n0 Celeb-synthesis/id0_id1_1.mp4\n')
            (dc/'metadata.json').write_text(json.dumps({'video.mp4':{'is_fake':True}}))
            # Only local DFD candidates; publisher full count remains unresolved.
            for parent in ['original_sequences/actors','manipulated_sequences/DeepFakeDetection']:(ff/parent/'c23/frames/u').mkdir(parents=True)
            a,b=build_membership(dict(ffpp=str(ff),cdf=str(cdf),dfdc=str(dc),df40=str(df40)))
            self.assertEqual(sum(x['dataset']=='ffpp_c23' for x in a),10)
            self.assertEqual(next(x for x in a if x['dataset']=='dfdc_labeled_test')['label'],'FAKE')
            self.assertEqual(len({x['unit_id'] for x in a}),len(a));self.assertEqual(len(b),0)

if __name__=='__main__':unittest.main()
