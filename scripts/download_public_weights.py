"""Plans only by default; no model/API requests and no secret handling."""
import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def make_plan(model, destination):
    download = model['download']
    if download['kind'] != 'hf':
        raise ValueError('Manual official release/terms verification required for this asset')
    if not re.fullmatch(r'[0-9a-f]{40}', download.get('revision', '')):
        raise ValueError('Pinned, verified model revision required')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', download['repo_id']):
        raise ValueError('Unexpected repository identifier')
    if not re.fullmatch(r'[a-z0-9_]+', model['id']):
        raise ValueError('Invalid asset directory identifier')
    return ['hf', 'download', download['repo_id'], '--revision', download['revision'],
            '--local-dir', str(Path(destination) / model['id']), '--include', *download['include']]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--weights-root', type=Path, default=Path('/mnt/data/DRSF/weights'))
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--accept-terms', action='store_true')
    args = parser.parse_args()
    models = json.loads((ROOT / 'configs/public_models.json').read_text())['models']
    if args.list or not args.model:
        print(json.dumps([dict(id=m['id'], availability=m['availability'], license=m['license']) for m in models], indent=2))
    else:
        model = next((m for m in models if m['id'] == args.model), None)
        if model is None:
            raise SystemExit('Unknown model; inspect --list')
        try:
            command = make_plan(model, args.weights_root)
        except ValueError as error:
            print(json.dumps(dict(status='MANUAL_ONLY', reason=str(error), official_page=model['official_weights_page'])))
            raise SystemExit(2)
        print(json.dumps(dict(status='DOWNLOAD_PLAN', command=command, notes=model['notes']), indent=2))
        if args.execute:
            if not args.accept_terms:
                raise SystemExit('Read the original component terms and explicitly use --accept-terms')
            subprocess.run(command, check=True)
