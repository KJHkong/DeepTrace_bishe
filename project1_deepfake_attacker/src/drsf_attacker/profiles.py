def select_scale_profile(action,level=None):
    from .runtime import profile
    return profile(action,level or ('canonical' if action in ['mouth_open_to_closed','eyes_open_to_closed'] else 'L1'))
