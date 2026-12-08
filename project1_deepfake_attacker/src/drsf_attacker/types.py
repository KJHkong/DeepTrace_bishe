from enum import Enum
from types import SimpleNamespace

class Status(str,Enum):
    SUCCESS='success';INVALID_INPUT='invalid_input';MODULE_FAILED='module_failed'

class Gate1Decision(SimpleNamespace):
    pass

class Observation(SimpleNamespace):
    def model_copy(self,deep=False):
        import copy
        return copy.deepcopy(self) if deep else copy.copy(self)
