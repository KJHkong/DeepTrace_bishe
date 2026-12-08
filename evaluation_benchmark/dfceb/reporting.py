"""Readable per-dataset/method exports; never pool shared REAL references."""
import csv
from pathlib import Path

FIELDS=['dataset_method','planned','valid','coverage','roc_auc','ap',
        'balanced_accuracy','fake_recall','real_fpr','precision','fake_f1','TP','TN','FP','FN']


def write_scorecard(output,metrics):
    output=Path(output)
    with (output/'scorecard.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS)
        writer.writeheader()
        for name,result in metrics.items():
            writer.writerow(dict(dataset_method=name,**{k:result.get(k) for k in FIELDS[1:]}))
    def percent(value):
        return 'N/A' if value is None else f'{value*100:.2f}'
    lines=['# Video-level classification results','',
           'FAKE is positive. Metrics use valid predictions; Coverage uses all planned units. '+
           'AUC/AP are shown on a 0–1 scale. Other rate columns are percentages. '+
           'Shared REAL references are reported per method, without pooled pseudo-replication.','',
           '|Dataset / Method|Valid / Planned|AUC|AP|BA (%)|Fake Recall (%)|Real FPR (%)|Fake F1 (%)|Coverage (%)|TP/TN/FP/FN|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for name,result in metrics.items():
        score=lambda k:'N/A' if result.get(k) is None else f'{result[k]:.4f}'
        cells=[name.replace('|','\\|'),f"{result['valid']}/{result['planned']}",score('roc_auc'),score('ap')]
        cells += [percent(result.get(k)) for k in ['balanced_accuracy','fake_recall','real_fpr','fake_f1','coverage']]
        cells += ['/'.join(str(result[k]) for k in ['TP','TN','FP','FN'])]
        lines.append('|'+ '|'.join(cells)+'|')
    with (output/'summary.md').open('x') as stream:
        stream.write('\n'.join(lines)+'\n')
