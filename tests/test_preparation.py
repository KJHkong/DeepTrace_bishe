"""Preparation helpers only; no models, real data, downloads, or GPU."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreparationTests(unittest.TestCase):
    def test_public_resource_ids_are_unique(self):
        for filename, key in [('public_models.json', 'models'), ('public_datasets.json', 'datasets')]:
            rows = json.loads((ROOT / 'configs' / filename).read_text())[key]
            self.assertEqual(len({r['id'] for r in rows}), len(rows))

    def test_prepared_hf_plans_have_explicit_revision_and_no_token(self):
        download = load('download_public_weights')
        models = json.loads((ROOT / 'configs/public_models.json').read_text())['models']
        for model in models:
            if model['download']['kind'] != 'hf':
                continue
            command = download.make_plan(model, Path('/tmp/research_weights'))
            self.assertIn('--revision', command)
            self.assertNotIn('--token', command)

    def test_pipeline_not_ready_when_internal_migration_is_pending(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'MIGRATION_STATE.json').write_text(json.dumps(dict(
                company_publication_authorization='PENDING', core_pipeline_implementation_present=False,
                modules={'fixture': 'PENDING'})))
            result = load('smoke_test').pipeline_readiness(root)
            self.assertFalse(result['pipeline_ready'])

    def test_approved_code_remains_distinct_from_real_model_validation(self):
        result=load('smoke_test').pipeline_readiness(ROOT)
        self.assertTrue(result['pipeline_ready'])
        self.assertFalse(result['real_models_verified'])
        self.assertFalse(result['target_5090_verified'])

    def test_environment_inspection_does_not_import_torch(self):
        import sys
        before = 'torch' in sys.modules
        report = load('check_environment').inspect_environment(gpu=False)
        self.assertEqual(report['GPU_check'], 'NOT_EXECUTED')
        self.assertEqual('torch' in sys.modules, before)


if __name__ == '__main__':
    unittest.main()
