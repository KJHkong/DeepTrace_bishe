"""Four distinct evaluation layers; never infer L4 from a private path."""
METHOD_ALIASES={'InSwap':'InSwapper','inswap':'InSwapper','InSwapper':'InSwapper',
 'MobSwap':'MobileSwap','MobileFaceSwap':'MobileSwap','MobileSwap':'MobileSwap',
 'FaceDan':'FaceDancer','facedancer':'FaceDancer','FaceDancer':'FaceDancer'}
EIGHT_METHODS=['BlendFace','InSwapper','SimSwap','UniFace','MobileSwap','e4s','FaceDancer','FSGAN']


def canonical_method(name):
    return METHOD_ALIASES.get(name,name)


def layer_for(unit):
    dataset=unit['dataset']
    if dataset=='ffpp_c23':return 'L1'
    if dataset in ['celebdf_v2','dfd_google_local_candidates','dfdc_labeled_test']:return 'L2'
    if dataset=='df40_ff':return 'L3'
    if dataset=='operational_private':return 'L4'
    raise ValueError('Unknown dataset layer: explicit registry entry required')
