"""Packaging checks are separate from real model acceptance."""
import argparse
import ast
import json
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]


def pipeline_readiness(root):
    root = Path(root)
    state = json.loads((root / 'MIGRATION_STATE.json').read_text())
    ready = (state['company_publication_authorization'] in ['APPROVED','APPROVED_USER_ATTESTATION']
             and state['core_pipeline_implementation_present'] is True)
    return dict(pipeline_ready=ready, real_models_verified=bool(state.get('real_models_verified',False)),target_5090_verified=bool(state.get('target_5090_verified',False)),
                status='REQUIRES_REAL_WEIGHT_AND_DATA_SMOKE' if ready else 'BLOCKED_IMPLEMENTATION_AND_AUTHORIZATION',
                no_mock_pipeline_result_produced=True, modules=state['modules'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--level', choices=['packaging', 'pipeline'], default='packaging')
    args = parser.parse_args()
    if args.level == 'pipeline':
        report = pipeline_readiness(ROOT)
        print(json.dumps(report, indent=2))
        raise SystemExit(2 if not report['pipeline_ready'] else 3)
    json_count = 0
    for path in ROOT.rglob('*.json'):
        json.loads(path.read_text())
        json_count += 1
    files = sorted((ROOT / 'scripts').glob('*.py'))
    for path in files:
        ast.parse(path.read_text(), filename=str(path))
    for filename in ['check_environment.py', 'setup_environment.py', 'download_public_weights.py']:
        runpy.run_path(str(ROOT / 'scripts' / filename), run_name='__packaging_import_only__')
    print(json.dumps(dict(status='PACKAGING_PASS_ONLY', json_files=json_count, python_syntax_files=len(files),
                         helper_imports=3, trained_model_loaded=False, pipeline=pipeline_readiness(ROOT)), indent=2))
