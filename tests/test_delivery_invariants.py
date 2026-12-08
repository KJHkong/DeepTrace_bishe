import bootstrap
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from drsf_common.io import rows,jsonout,bind
from bass.external_metrics import external_agreement,business_complementarity
from bass.support_metrics import evidence_diversity
from deeptrace.runner import validate_config

class InvariantTests(unittest.TestCase):
    def test_task_file_supports_json_array_and_jsonl(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tasks.json';p.write_text(json.dumps([dict(sample_id='a')],indent=2))
            self.assertEqual(rows(p),[dict(sample_id='a')])
            p.write_text('{"sample_id":"a"}\n{"sample_id":"b"}\n')
            self.assertEqual(len(rows(p)),2)
    def test_frozen_metric_formulas_have_independent_expected_values(self):
        a=np.arange(100,dtype=np.float32).reshape(10,10)/100;v=np.ones((10,10),bool)
        b=1-a
        self.assertAlmostEqual(external_agreement(a,a,v,.1)['score'],100.)
        self.assertAlmostEqual(external_agreement(a,b,v,.1)['score'],0.)
        # New top10 occupies a disjoint region; one of two refs supports all.
        result=business_complementarity(a,b,dict(hifinet=b,omnifd=a),v,.1)
        self.assertAlmostEqual(result['novelty'],1.)
        self.assertAlmostEqual(result['support_mean'],.5)
        self.assertAlmostEqual(result['score'],100*np.sqrt(.5))
        self.assertAlmostEqual(evidence_diversity(a,b,v)['score'],0.)
    def test_loss_budget_must_be_positive(self):
        config=dict(variant='raw',channels=['rgb'],loss='huber',device='cpu',epochs=1,batch_size=1,learning_rate=.001,channel_weights=[0.])
        with self.assertRaises(ValueError):validate_config(config)

if __name__=='__main__':unittest.main()
