"""Original observation-only controlled-Source rule. No service/client bundled."""
import math
from .types import Status
FAMILIES={a:a.split("_")[0] for a in ["mouth_closed_to_open","mouth_open_to_closed","eyes_open_to_closed","frontal_to_left","keep_frontal","frontal_to_right"]}

def assess_day10_actions(analysis,*,config,quality):
    r=analysis.model_copy(deep=True);r.module='source_rule_filter'
    r.data.update(rule_version=config.version,rule_scope=config.scope,eligibility='review',reasons=[],candidate_actions=[],fallback_pose=False)
    def end(state,reason):r.data.update(eligibility=state,reasons=[reason]);return r
    if not config.enabled or not config.controlled_sources or config.face_count_policy!='controlled_source_or':return end('review','controlled_pilot_not_enabled')
    if r.error or r.status!=Status.SUCCESS or r.mock:return end('error','source_analysis_failed')
    try:
        obs=r.data['observations'];hog=obs['face_count']['count'];lp=obs['liveportrait']['face_count']
        if type(hog) is not int or type(lp) is not int:raise ValueError()
        single=hog==1 or lp==1
        r.data['single_face_policy']=dict(policy='HOG==1 OR LP==1',hog=hog,lp=lp,confirmed=single,assumption='controlled input defaults to single-face')
        if not single:return end('ineligible' if hog==lp==0 else 'review','neither_backend_confirms_single_face')
        if quality.get('status')!='pilot_basic_checks_passed':return end('review','source_basic_usability_not_met')
        n=obs['nisp'];s=n['scores'];m=r.data['measurements']
        if n['status']!='success' or any(type(s[k]) not in (float,int) or not math.isfinite(s[k]) or not 0<=s[k]<=1 for k in ['mouth','blink','frontal','left','right']):
            return end('error','nisp_unavailable_or_invalid')
    except (KeyError,ValueError,TypeError):return end('error','required_source_observation_missing')
    yaw,pitch,roll=[m.get(k+'_degrees') for k in ['yaw','pitch','roll']]
    pose_available=all(type(v) in (float,int) and math.isfinite(v) for v in [yaw,pitch,roll])
    view=pose_available and abs(yaw)<=25 and abs(pitch)<=30 and abs(roll)<=20
    lip=m.get('lip_ratio');eyes=m.get('eye_ratios');actions=[]
    if view and lip is not None and lip<=config.closed_lip_max and s['mouth']<=config.mouth_closed_score_max:actions.append('mouth_closed_to_open')
    if view and lip is not None and lip>=config.open_lip_min and s['mouth']>=config.mouth_open_score_min:actions.append('mouth_open_to_closed')
    if (view and eyes is not None and len(eyes)==2 and min(eyes)>=config.eye_open_min
        and abs(eyes[0]-eyes[1])<=config.eye_asymmetry_max and s['blink']<=config.blink_score_max):actions.append('eyes_open_to_closed')
    frontal=pose_available and abs(yaw)<=config.frontal_yaw_max and abs(pitch)<=config.frontal_pitch_max and abs(roll)<=config.frontal_roll_max and max(s['left'],s['right'])<=config.side_score_max
    normal_pose=frontal and s['frontal']>=config.frontal_score_min
    fallback=not actions and frontal and s['frontal']>=config.fallback_frontal_score_min
    if normal_pose or fallback:actions+=['frontal_to_left','keep_frontal','frontal_to_right']
    r.data.update(candidate_actions=actions,fallback_pose=bool(fallback),action_decisions={a:dict(eligible=a in actions,reason='concordant_pilot_observations' if a in actions else 'source_not_suitable_or_unknown') for a in FAMILIES},
        state_semantics='pilot estimates; eye visibility proxy; no truth/probability or production calibration')
    return end('eligible' if actions else 'review','pose_fallback_pilot' if fallback else 'supported_actions_available' if actions else 'no_suitable_action_or_pose_fallback')
