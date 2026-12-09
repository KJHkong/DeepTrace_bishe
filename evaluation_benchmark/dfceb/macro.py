"""Equal-method Macro and joint source bootstrap; no pooled shared REAL scores."""
import numpy as np
from .metrics import classification_metrics
from .layer_protocol import canonical_method


def method_macro(records,expected_methods,iterations=2000,seed=1209):
    expected=[canonical_method(m) for m in expected_methods]
    if not expected or len(set(expected))!=len(expected):raise ValueError('Distinct predeclared method list required')
    if type(iterations) is not int or iterations<0:raise ValueError('Nonnegative bootstrap budget required')
    rows=[dict(row,method=canonical_method(row['method'])) for row in records]
    if any(row['method'] not in expected for row in rows):raise ValueError('Unexpected method in macro population')
    def per_method(sample):
        result={}
        for method in expected:
            chosen=[r for r in sample if r['method']==method]
            result[method]=classification_metrics([r['label'] for r in chosen],[r.get('score') for r in chosen],len(chosen)) if chosen else None
        return result
    by_method=per_method(rows)
    keys=['roc_auc','ap','balanced_accuracy','fake_recall','real_fpr','precision','fake_f1']
    def means(values,key):
        finite=[v[key] for v in values.values() if v is not None and v[key] is not None]
        return (float(np.mean(finite)) if len(finite)==len(expected) else None,float(np.mean(finite)) if finite else None)
    result=dict(expected_methods=expected,per_method=by_method,missing_methods=[m for m,v in by_method.items() if v is None or v['roc_auc'] is None],
                logical_real_rows=sum(r['label']=='REAL' for r in rows),unique_real_groups=len({r.get('group_id') or r['unit_id'] for r in rows if r['label']=='REAL'}),pooling=False)
    for key in keys:
        full,available=means(by_method,key);name='auc' if key=='roc_auc' else key
        result['macro_'+name]=full;result['available_method_macro_'+name]=available
    groups={}
    for row in rows:groups.setdefault(row.get('group_id') or row['unit_id'],[]).append(row)
    auc=[];ap=[];rng=np.random.default_rng(seed);group_ids=list(groups)
    if len(groups)>=2:
        for _ in range(iterations):
            sample=[r for group in rng.choice(group_ids,len(group_ids),replace=True) for r in groups[group]]
            values=per_method(sample);a,_=means(values,'roc_auc');p,_=means(values,'ap')
            if a is not None:auc.append(a);ap.append(p)
    result['bootstrap']=dict(iterations=iterations,seed=seed,resampling='one shared group draw across all methods',groups=len(groups),valid_resamples=len(auc),
      macro_auc_95=np.quantile(auc,[.025,.975]).tolist() if auc else None,macro_ap_95=np.quantile(ap,[.025,.975]).tolist() if ap else None)
    return result
