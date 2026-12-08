"""Read only summary of a completed data-integrity release; no model calls."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--release',required=True);a=p.parse_args()
root=Path(a.release);receipt=root/'integrity/receipt.json'
if not receipt.is_file():raise SystemExit('Release audit incomplete: receipt absent; do not freeze')
r=json.loads(receipt.read_text())
print(json.dumps({k:r[k] for k in ['status','planned','valid','summaries','mixed_label_identical_sequence_groups','raw_video_decode_executed']},ensure_ascii=False,indent=2))
