"""Formal CLI threshold provenance; data independence requires its own audit."""
import math
from pathlib import Path
from .io import read,bind

def resolve_threshold(requested,calibration_receipt,manifest):
    if calibration_receipt is None:
        if isinstance(requested,bool) or requested!=.5:
            raise ValueError('Non-default threshold requires independent calibration receipt')
        return dict(threshold=.5,source='PREDECLARED_FIXED_0.5',test_threshold_selection=False)
    data=read(calibration_receipt)
    if requested!=.5:raise ValueError('Use threshold from receipt, not an additional override')
    if data.get('test_used') is not False or data.get('test_membership',{}).get('sha256')!=bind(manifest)['sha256']:
        raise ValueError('Calibration receipt/Test membership identity mismatch')
    value=data.get('threshold')
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError('Finite calibrated threshold required')
    if not data.get('calibration_manifest',{}).get('sha256'):
        raise ValueError('Bound calibration manifest required')
    return dict(threshold=value,source='INDEPENDENT_CALIBRATION_RECEIPT',receipt=bind(calibration_receipt),
                test_threshold_selection=False,independence_scope='recorded unit/group audit; not identity certification')
