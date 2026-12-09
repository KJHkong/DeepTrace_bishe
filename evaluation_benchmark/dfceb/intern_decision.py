"""Intern-Decision official HF backend, candidate logits and optional strict LoRA.
Sources: https://huggingface.co/internlm/Intern-Decision-2B
https://github.com/InternLM/Intern-Decision ; upstream code is loaded, not vendored.
"""
import copy,hashlib,importlib.util,json,os,sys
from pathlib import Path
from .io import bind,sha256
from .score_semantics import global_decision


def validate_lora_keys(actual,expected):
    if not expected or set(actual)!=set(expected):
        raise ValueError('LoRA checkpoint keys must exactly match configured adapter state')


def checkpoint_binding(folder):
    folder=Path(folder);index=folder/'model.safetensors.index.json'
    names=sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
    for name in names:
        p=Path(name)
        if p.is_absolute() or '..' in p.parts:raise ValueError('Checkpoint index path escape')
    metadata=['model.safetensors.index.json','config.json','tokenizer.json','tokenizer_config.json','chat_template.jinja','preprocessor_config.json','added_tokens.json','special_tokens_map.json','vocab.json','merges.txt','video_preprocessor_config.json']
    files={name:bind(folder/name) for name in names+metadata if (folder/name).is_file()}
    if not all(name in files for name in names):raise FileNotFoundError('Incomplete base checkpoint')
    return dict(files=files,identity_sha256=hashlib.sha256(json.dumps({n:b['sha256'] for n,b in sorted(files.items())},sort_keys=True).encode()).hexdigest())


class InternDecisionAdapter:
    @staticmethod
    def make_request(config,path):
        criteria=config['criteria']
        if len(criteria)!=2 or set(criteria)!={'REAL','FAKE'}:raise ValueError('Explicit REAL/FAKE choices required')
        if '<decision>' in config['instructions'] or '<decision>' in config['state']:raise ValueError('Reserved marker in evidence')
        return dict(state=config['state'],images=[str(path)],questions={config['global_field']:dict(type='choice',instructions=config['instructions'],criteria=dict(criteria))})

    def __init__(self,config):
        import torch
        self.config=config;self.temperature=config.get('temperature',1.)
        self.make_request(config,'validation_only')
        global_decision(['global'],[[0.,0.]],'global',list(config['criteria']),self.temperature)
        device=config.get('device','cpu')
        if device not in ['cpu','cuda:0']:raise ValueError('Explicit CPU or one visible GPU required')
        if device=='cuda:0' and (not os.environ.get('CUDA_VISIBLE_DEVICES') or ',' in os.environ['CUDA_VISIBLE_DEVICES']):
            raise ValueError('Select one own idle physical GPU explicitly')
        inference=Path(config['inference_file'])
        if not config.get('inference_sha256') or sha256(inference)!=config['inference_sha256']:
            raise ValueError('Bind the inspected official inference.py SHA before loading')
        # Backend source is syntax-checked before expensive checkpoint I/O.
        compile(inference.read_text(),str(inference),'exec')
        if config.get('official_repo'):
            sys.path.insert(0,str(Path(config['official_repo']).resolve()))
        binding=checkpoint_binding(config['checkpoint'])
        if config.get('checkpoint_identity_sha256') and binding['identity_sha256']!=config['checkpoint_identity_sha256']:
            raise ValueError('Base checkpoint drift')
        name='dfceb_official_intern_'+sha256(inference)[:16]
        spec=importlib.util.spec_from_file_location(name,inference);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
        self.backend=module.HFBackend(checkpoint=config['checkpoint'],device=device,dtype=config.get('dtype','bfloat16'),max_length=config.get('max_length',8192),attn_implementation=config.get('attn_implementation','sdpa'))
        adapter_binding=None
        if config.get('lora_path'):
            from peft import PeftConfig,get_peft_model,get_peft_model_state_dict
            from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
            lora=Path(config['lora_path']);pc=PeftConfig.from_pretrained(lora)
            self.backend.model=get_peft_model(self.backend.model,pc)
            state=load_peft_weights(lora,device='cpu')
            validate_lora_keys(state,get_peft_model_state_dict(self.backend.model))
            result=set_peft_model_state_dict(self.backend.model,state)
            if result.unexpected_keys:raise ValueError('Unexpected LoRA keys')
            adapter_binding={p.name:bind(p) for p in sorted(lora.iterdir()) if p.name in ['adapter_config.json','adapter_model.safetensors','adapter_model.bin']}
        self.backend.model.eval()
        for parameter in self.backend.model.parameters():parameter.requires_grad_(False)
        self.parameter_versions=[p._version for p in self.backend.model.parameters()]
        self.metadata=dict(checkpoint=binding,lora=adapter_binding,inference=bind(inference),model_type=self.backend.model.config.model_type,
          global_field=config['global_field'],criteria=config['criteria'],temperature=self.temperature,official_compiler=bind(Path(config['official_repo'])/'src/inputs/schema.py') if config.get('official_repo') else None,
          probability_semantics='softmax of allowed decision-token logits, conditional on two candidates; not calibrated deepfake posterior',
          prompt=dict(state=config['state'],instructions=config['instructions'],sha256=hashlib.sha256(json.dumps(self.make_request(config,'IMAGE_PLACEHOLDER'),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()),
          device=device,dtype=config.get('dtype','bfloat16'),attn_implementation=config.get('attn_implementation','sdpa'),training_sources=config.get('training_sources','UNKNOWN'),image_processor='unmodified checkpoint processor',automatic_truncation=False)
    def score(self,path,frame):
        request=self.make_request(self.config,path)
        compiled,batch,positions=self.backend.encode(request)
        import torch
        with torch.inference_mode():
            output=self.backend.model(**batch.to(self.backend.device),use_cache=False,logits_to_keep=positions.to(self.backend.device)).logits[0]
        if compiled.fields!=(self.config['global_field'],):raise ValueError('Expected the declared global field only')
        symbols=compiled.symbols[self.config['global_field']]
        ids=[self.backend.tokenizer.encode(symbol,add_special_tokens=False) for symbol in symbols]
        if any(len(x)!=1 for x in ids):raise ValueError('Decision candidates must be single tokens')
        ids=[x[0] for x in ids]
        if len(set(ids))!=2:raise ValueError('Candidate token collision')
        logits=output[0,ids].float().cpu().tolist()
        if self.parameter_versions!=[p._version for p in self.backend.model.parameters()]:raise RuntimeError('Model parameter version changed during inference')
        selected=global_decision(list(compiled.fields),[logits],self.config['global_field'],list(self.config['criteria']),self.temperature)
        return dict(score=selected['p_fake'],preprocessing=dict(processor='checkpoint defaults',input_tokens=int(batch['input_ids'].shape[-1]),image_grid_thw=batch.get('image_grid_thw').cpu().tolist() if batch.get('image_grid_thw') is not None else None),
          metadata=dict(score_source='native_decision_token_logits',model_parameters_unchanged=True,GPU_memory_peak_bytes=torch.cuda.max_memory_allocated(self.backend.device) if self.backend.device.type=='cuda' else 0,candidate_symbols=list(symbols),candidate_token_ids=ids,decision_positions=positions.cpu().tolist(),**selected))
