"""Explicit score direction. No natural-language confidence conversion."""
import math


def class_probabilities(logits,labels,temperature=1.0):
    if len(labels)!=2 or set(labels)!={'REAL','FAKE'} or len(logits)!=2:
        raise ValueError('Exactly two explicitly mapped class logits required')
    if isinstance(temperature,bool) or not math.isfinite(temperature) or temperature<=0:
        raise ValueError('Positive explicit temperature required')
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in logits):
        raise ValueError('Finite original numeric logits required')
    # Stable softmax at T=1 followed by the official candidate calibration.
    top=max(logits);weights=[math.exp(x-top) for x in logits];total=sum(weights)
    probabilities=[x/total for x in weights]
    if temperature!=1:
        logs=[math.log(x)/temperature if x else -math.inf for x in probabilities]
        maximum=max(logs);weights=[math.exp(x-maximum) for x in logs];total=sum(weights)
        probabilities=[x/total for x in weights]
    return dict(zip(labels,probabilities))


def global_decision(fields,logits,global_field,labels,temperature=1.0):
    if len(fields)!=len(logits) or len(set(fields))!=len(fields) or global_field not in fields:
        raise ValueError('One explicit global decision field required; no region averaging')
    selected=list(logits[fields.index(global_field)])
    probabilities=class_probabilities(selected,labels,temperature)
    return dict(p_fake=probabilities['FAKE'],probabilities=probabilities,
                global_field=global_field,candidate_logits=selected,temperature=temperature)
