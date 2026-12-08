from collections import Counter
import hashlib
from .profiles import select_scale_profile
SCALE_ACTIONS=("mouth_closed_to_open","mouth_open_to_closed","eyes_open_to_closed","frontal_to_left","frontal_to_right")

class ScaleScheduler:
    """Balance five supported actions, then levels; never fill unsupported quotas."""
    def __init__(self,seed=2026102910):
        self.seed=seed;self.actions=Counter();self.levels=Counter();self.seen=set();self.last_selection=None
    def planning_key(self,task):
        acts=task['source_decision']['data']['candidate_actions']
        return len(acts),hashlib.sha256((str(self.seed)+':'+task['task_id']).encode()).hexdigest()
    def select(self,decision):
        data=decision.data;sha=data['source_sha256']
        actions=[a for a in data.get('candidate_actions',[]) if a in SCALE_ACTIONS]
        if data['eligibility']!='eligible' or sha in self.seen or not actions:return None
        tie=lambda value:hashlib.sha256((str(self.seed)+':'+sha+':'+value).encode()).hexdigest()
        action=min(actions,key=lambda a:(self.actions[a],tie(a)))
        levels=['canonical'] if action in ('mouth_open_to_closed','eyes_open_to_closed') else ['L1','L2','L3']
        level=min(levels,key=lambda l:(self.levels[action,l],tie(action+':'+l)))
        self.last_selection=dict(seed=self.seed,method='least-used compatible action, then least-used level; SHA tie',
            candidates=actions,action_counts_before=dict(self.actions),selected_action=action,selected_level=level)
        self.seen.add(sha);self.actions[action]+=1;self.levels[action,level]+=1
        return select_scale_profile(action,level)
