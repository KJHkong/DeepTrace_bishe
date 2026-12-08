"""Portable cache-only training; original head/loss/selection arithmetic retained."""
import io
import time
from pathlib import Path
import numpy as np
import torch
from drsf_common.io import read,rows,bind,check,jsonout,jsonlout,write_bytes,npzout
from .training_core import TrainingData,create_head,distributions,infer,validation_objective
from .losses import response_loss
from .spatial_metrics import spatial_metrics


def validate_config(config):
    if config['variant'] not in ['raw','sat_pooled']:raise ValueError('Unknown target scale')
    if config['channels'] not in [['rgb'],['ssim'],['df2'],['rgb','ssim','df2','dct','wavelet_sub2'],
                                  ['rgb','ssim','df2','H1','H3','dct','wavelet_sub2','ssim_boundary','dct_face']]:
        raise ValueError('Only final single/five/nine banks')
    if config['loss'] not in ['huber','foreground_weighted','partition']:raise ValueError('Unknown loss')
    if config['device']!='cpu' and config['device']!='cuda:0':raise ValueError('Use CPU or one CUDA-visible GPU')
    for key in ['epochs','batch_size']:
        if type(config[key]) is not int or config[key]<1:raise ValueError('Positive finite training budget required')
    if not np.isfinite(config['learning_rate']) or config['learning_rate']<=0:raise ValueError('Invalid learning rate')
    if len(config['channel_weights'])!=len(config['channels']) or not all(np.isfinite(w) and w>=0 for w in config['channel_weights']) or sum(config['channel_weights'])<=0:
        raise ValueError('Explicit nonnegative channel loss budget required')


def train(config,output):
    validate_config(config);output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);device=config['device']
    if device.startswith('cuda'):
        if not torch.cuda.is_available():raise RuntimeError('Selected CUDA unavailable')
        from drsf_attacker.runtime import gpu_idle
        import os
        selected=os.environ.get('CUDA_VISIBLE_DEVICES')
        if not selected or ',' in selected:raise ValueError('Explicit single visible GPU required')
        gpu_idle(selected)
    bindings={k:bind(config[k]) for k in ['dataset_manifest','feature_manifest']}
    jsonout(output/'run_config.json',dict(config,inputs=bindings,torch=str(torch.__version__),
             input_kind='public_frozen_CLIP_cache',base_weights_not_included=True,classification_branch_updated=False))
    data=TrainingData(bindings['dataset_manifest'],bindings['feature_manifest'],config['channels'],config['variant'])
    stats=distributions(data);jsonout(output/'train_statistics.json',stats)
    head=create_head(config['channels'],config.get('seed',1202)).to(device)
    optimizer=torch.optim.AdamW(head.parameters(),lr=config['learning_rate'],weight_decay=.01)
    best=float('inf');bestpath=None;history=[];start=time.monotonic()
    for epoch in range(1,config['epochs']+1):
        head.train();losses=[];order=np.random.default_rng(config.get('seed',1202)+epoch).permutation(data.splits['train'])
        for begin in range(0,len(order),config['batch_size']):
            batch=order[begin:begin+config['batch_size']];x,target,coverage,available=data.batch(batch,device)
            optimizer.zero_grad(set_to_none=True)
            loss=response_loss(head(x),target,coverage,available,config['channel_weights'],mode=config['loss'],
                               thresholds=stats['thresholds'],foreground_weights=stats['foreground_weights'])
            loss.backward()
            if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()):
                raise RuntimeError('Nonfinite train state; no repair')
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.);optimizer.step();losses.append(float(loss.detach()))
        predictions=infer(head,data,data.splits['validation'],device)
        objectives=validation_objective(predictions,data,data.splits['validation'])
        active=[(v,w) for v,w in zip(objectives,config['channel_weights']) if v is not None and w>0]
        if not active:raise RuntimeError('No valid Validation objective')
        score=sum(v*w for v,w in active)/sum(w for v,w in active)
        path=output/'checkpoints'/f'epoch{epoch:03d}.pt'
        if score<best:best=score;bestpath=path
        history.append(dict(epoch=epoch,training_loss=float(np.mean(losses)),validation_partition_huber=score,validation_per_channel=objectives))
        buffer=io.BytesIO();torch.save(dict(head_state_dict={k:v.detach().cpu() for k,v in head.state_dict().items()},
                   config=config,inputs=bindings,epoch=epoch,selection_uses='Validationonly'),buffer)
        write_bytes(path,buffer.getvalue())
    try:state=torch.load(bestpath,map_location='cpu',weights_only=True)
    except TypeError:state=torch.load(bestpath,map_location='cpu')
    head.load_state_dict(state['head_state_dict'],strict=True);head.eval()
    metrics=[];prediction_records=[];mean=data.train_mean()
    for split in ['validation','test']:
        indices=data.splits[split];pred=infer(head,data,indices,device)
        saved=npzout(output/'predictions'/(split+'.npz'),dict(predictions=pred))
        for local,i in enumerate(indices):
            row=data.rows[i]
            prediction_records.append(dict(sample_id=row['sample_id'],split=split,index=local,array=saved,
                 image_sha256=row['after_sha256'],channels=config['channels'],variant=config['variant']))
            for j,c in enumerate(config['channels']):
                if not data.available[i,j]:continue
                for candidate,p in [('trained_head',pred[local,j]),('train_only_mean',mean[j]),('zero',np.zeros((16,16),np.float32))]:
                    metrics.append(dict(sample_id=row['sample_id'],split=split,channel=c,candidate=candidate,
                        **spatial_metrics(p,data.targets[i,j],data.coverage[i,0],prediction_threshold=stats['thresholds'][j],
                           target_threshold=stats['thresholds'][j],target_semantics='raw_response' if config['variant']=='raw' else 'normalized_response')))
    jsonlout(output/'metrics_per_sample.jsonl',metrics);jsonlout(output/'predictions.jsonl',prediction_records);jsonout(output/'history.json',history)
    summary=[]
    for split in ['validation','test']:
        for c in config['channels']:
            for candidate in ['trained_head','train_only_mean','zero']:
                selected=[r for r in metrics if r['split']==split and r['channel']==c and r['candidate']==candidate]
                item=dict(split=split,channel=c,candidate=candidate,available_N=len(selected))
                for key in ['masked_l1','pearson','iou','dice','mask_f1','predicted_area_ratio','reference_coverage']:
                    values=[r[key] for r in selected if r[key] is not None]
                    item[key]=float(np.mean(values)) if values else None;item[key+'_defined_N']=len(values)
                summary.append(item)
    jsonout(output/'metrics.json',dict(results=summary,pixel_GT=False,scope='agreement with BASS weak references'))
    jsonout(output/'receipt.json',dict(status='HEAD_TRAINING_COMPLETE',selected_checkpoint=bind(bestpath),
             elapsed_seconds=time.monotonic()-start,updates=sum((len(data.splits['train'])+config['batch_size']-1)//config['batch_size'] for _ in history),
             classification_branch_updated=False,base_weights_loaded=False,pixel_GT=False,split_counts={k:len(v) for k,v in data.splits.items()}))
    return read(output/'receipt.json')
