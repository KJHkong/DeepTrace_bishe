"""Private/public native model bridge; no model implementation is bundled."""
import importlib,math
from .io import bind
from .score_semantics import class_probabilities


def load_factory(config):
    module,name=config['factory'].split(':',1)
    return getattr(importlib.import_module(module),name)(config)


class NativeDetectorAdapter:
    def __init__(self,config):
        self.config=config;self.labels=config['labels'];self.temperature=config.get('temperature',1.)
        class_probabilities([0.,0.],self.labels,self.temperature)
        checkpoint=bind(config['checkpoint'])
        if config.get('checkpoint_sha256') and checkpoint['sha256']!=config['checkpoint_sha256']:
            raise ValueError('Checkpoint SHA drift before model load')
        self.backend=load_factory(config)
        self.metadata=dict(checkpoint=checkpoint,labels=self.labels,temperature=self.temperature,
          score_source='native_classifier_logits',backend=getattr(self.backend,'metadata',{}))
    def score(self,path,frame):
        result=self.backend.score_raw(path)
        if 'logits' not in result:raise ValueError('Native classifier logits required; confidence is not p_FAKE')
        probabilities=class_probabilities(result['logits'],self.labels,self.temperature)
        raw=class_probabilities(result['logits'],self.labels,1.)
        if 'p_fake' in result:
            reported=result['p_fake']
            if not isinstance(reported,(int,float)) or not math.isfinite(reported) or abs(reported-raw['FAKE'])>self.config.get('probability_tolerance',1e-5):
                raise ValueError('Native probability/logits class direction mismatch')
        return dict(score=probabilities['FAKE'],preprocessing=result.get('preprocessing'),metadata=dict(
          score_source='native_classifier_logits',class_labels=self.labels,raw_logits=result['logits'],native_p_fake=raw['FAKE'],temperature=self.temperature))
