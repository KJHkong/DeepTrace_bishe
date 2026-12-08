"""Retain official After-only test transforms; omit the evaluation GT loader."""
import copy


def without_ground_truth_loading(test_pipeline):
    expected=['LoadImageFromFile','FaceCrop','Resize','LoadMaskAnnotations','PackImageInputs']
    if [step['type'] for step in test_pipeline]!=expected:
        raise ValueError('Unexpected official spatial test pipeline;requires explicit audit')
    return [copy.deepcopy(step) for step in test_pipeline if step['type']!='LoadMaskAnnotations']
