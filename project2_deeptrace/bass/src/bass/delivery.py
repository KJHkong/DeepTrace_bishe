"""Portable delivery of frozen external metrics and fixed-scale visualizations.
External support is not pixel truth. Missing references stay None, not zero.
"""
import html
from pathlib import Path
import numpy as np
from PIL import Image
from drsf_common.io import rows,read,bind,check,jsonout,jsonlout,safe_id,load_rgb
from .pipeline import CHANNELS,artifact_index
from .external_metrics import external_agreement,business_complementarity,raw_topk
from .support_metrics import evidence_diversity,positive_support


def _mean(values):
    values=[float(x) for x in values if x is not None]
    return float(np.mean(values)) if values else None


def _reference_maps(item,sha,shape):
    if item.get('coordinate_space')!='after_original_raster' or item['after_sha256']!=sha:
        raise ValueError('External reference coordinate/SHA conflict')
    if not set(item['models'])<= {'hifinet','omnifd'}:
        raise ValueError('Only independent HiFi-Net/OmniFD support allowed')
    scores={};positives={}
    for name,record in item['models'].items():
        if not record.get('checkpoint_sha256') or record.get('semantics') not in ['continuous_score','raw_distance','probability','logit']:
            raise ValueError('Reference checkpoint/score semantics required')
        a=np.load(check(record['map']),allow_pickle=False)
        if a.shape!=shape or a.ndim!=2 or not np.isfinite(a).all():raise ValueError('Reference grid/values invalid')
        scores[name]=a
        if record.get('positive'):
            p=np.load(check(record['positive']),allow_pickle=False)
            if p.shape!=shape or not np.isfinite(p).all():raise ValueError('Positive mask grid invalid')
            if p.dtype==bool:positives[name]=p
            elif 'positive_threshold' in record:positives[name]=p>=record['positive_threshold']
            else:raise ValueError('Official positive threshold required; no inferred threshold')
    return scores,positives


def evaluate_references(raw_run,references,output):
    raw_run=Path(raw_run);records=rows(raw_run/'raw_manifest.jsonl');index=artifact_index(references)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False);details=[]
    for row in records:
        with np.load(check(row['raw']),allow_pickle=False) as z:
            valid=z['valid']>0
            reference,positive=_reference_maps(index[row['after_sha256']],row['after_sha256'],valid.shape) if row['after_sha256'] in index else ({},{})
            for channel in CHANNELS:
                base=dict(sample_id=row['sample_id'],split=row['split'],generator=row.get('generator','UNKNOWN'),channel=channel,
                          available=row['channel_availability'][channel],D1=None,D2=None,D3=None,PPS=None,D4=None)
                if not base['available']:
                    details.append(base);continue
                candidate=z[channel];budgets=[]
                for fraction in [.05,.10]:
                    d1={name:external_agreement(candidate,a,valid,fraction) for name,a in reference.items()}
                    d2=business_complementarity(z['rgb'],candidate,reference,valid,fraction)
                    cm,_=raw_topk(candidate,valid,fraction);bm,_=raw_topk(z['rgb'],valid,fraction)
                    pps=positive_support(cm&~bm,positive,valid) if cm is not None and bm is not None else {}
                    budgets.append(dict(fraction=fraction,D1=d1,D2=d2,PPS=pps))
                d3=evidence_diversity(z['rgb'],candidate,valid)
                base.update(D1=_mean([_mean([v['score'] for v in b['D1'].values()]) for b in budgets]),
                            D2=_mean([b['D2']['score'] for b in budgets]),D3=d3['score'],
                            PPS=_mean([b['PPS'].get('PPS_'+n) for b in budgets for n in ['hifinet','omnifd']]),
                            budgets=budgets,D3_details=d3,foreground_fraction=float(np.mean(candidate[valid]>=.1)))
                details.append(base)
    summary=[];groups=[]
    for channel in CHANNELS:
        for group in [None]+sorted({r.get('generator','UNKNOWN') for r in records}):
            selected=[r for r in details if r['channel']==channel and (group is None or r['generator']==group)]
            item=dict(channel=channel,planned_N=len(selected),available_N=sum(r['available'] for r in selected))
            for metric in ['D1','D2','D3','PPS','foreground_fraction']:
                item[metric]=_mean([r.get(metric) for r in selected]);item[metric+'_defined_N']=sum(r.get(metric) is not None for r in selected)
            if group is None:summary.append(item)
            else:groups.append(dict(item,generator=group))
    result=dict(samples=len(records),scorecard=summary,generator_groups=groups,D4=None,pixel_GT=False,
                reference_models=['hifinet','omnifd'],area_budgets=[.05,.10],
                raw_manifest=bind(raw_run/'raw_manifest.jsonl'),references=bind(references),
                interpretation='Agreement/complementarity only; model-derived maps are not independent truth')
    jsonlout(output/'per_sample.jsonl',details);jsonout(output/'scorecard.json',result)
    return result


def build_gallery(raw_run,output):
    """Native-coordinate overlay; fixed [0,1] color scale, never per-image minmax."""
    records=rows(Path(raw_run)/'raw_manifest.jsonl');output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    assets=output/'assets';assets.mkdir();sections=[]
    for row in records:
        sid=safe_id(row['sample_id']);cells=[]
        with np.load(check(row['raw']),allow_pickle=False) as z:
            for role in ['before','after']:
                check(dict(path=row[role+'_path'],sha256=row[role+'_sha256']))
                name=f'{sid}_{role}.png';Image.fromarray(load_rgb(row[role+'_path'])).save(assets/name)
                cells.append(f'<figure><figcaption>{role}</figcaption><img loading="lazy" src="assets/{name}"></figure>')
            for c in CHANNELS:
                if not row['channel_availability'][c]:cells.append(f'<figure>{c}: N/A</figure>');continue
                value=z[c];valid=z['valid']>0
                if value.shape!=z['after'].shape[:2] or not np.isfinite(value).all():raise ValueError('Gallery coordinate conflict')
                heat=np.stack([np.clip(value,0,1),np.zeros_like(value),1-np.clip(value,0,1)],axis=-1)*255
                overlay=np.where(valid[...,None],.6*z['after']+.4*heat,z['after']).astype(np.uint8)
                name=f'{sid}_{c}.png';Image.fromarray(overlay).save(assets/name)
                cells.append(f'<figure><figcaption>{c} · Raw overlay</figcaption><img loading="lazy" src="assets/{name}"></figure>')
        sections.append('<section><h2>'+html.escape(sid+' / '+row.get('generator','UNKNOWN'))+'</h2><div class="grid">'+''.join(cells)+'</div></section>')
    page='<!doctype html><html lang="zh"><meta charset="utf-8"><title>BASS public-run gallery</title><style>body{font:16px system-ui;background:#111;color:#eee;padding:20px}.grid{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;width:220px}img{max-width:220px;max-height:260px;object-fit:contain}section{border-top:1px solid #555;padding:16px 0}</style><h1>BASS Before / After / nine-channel Raw overlays</h1><p>Weak spatial evidence; fixed [0,1] display. Missing channels: N/A. Human quality review remains pending.</p>'+''.join(sections)+'</html>'
    index=output/'index.html';index.write_text(page,encoding='utf-8')
    jsonout(output/'receipt.json',dict(N=len(records),raw_manifest=bind(Path(raw_run)/'raw_manifest.jsonl'),index=bind(index),fixed_scale=[0,1],pixel_GT=False))
    return index
