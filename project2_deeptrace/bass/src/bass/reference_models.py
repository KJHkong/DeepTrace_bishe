"""Official model modules, strict active-weight checks, After-only inference."""
import copy
import os
import sys
from pathlib import Path
import numpy as np


class HiFiAdapter:
    def __init__(self,root,device='cuda:0'):
        import torch
        import torch.nn as nn
        self.torch=torch;self.device=torch.device(device);self.root=Path(root);self.repo=self.root/'external/HiFi_IFDL'
        sys.path.insert(0,str(self.repo));os.chdir(self.repo)
        from models.seg_hrnet import get_seg_model
        from models.seg_hrnet_config import get_cfg_defaults
        from models.NLCDetection_api import NLCDetection
        from utils.custom_loss import IsolatingLossFunction
        from HiFi_Net import HiFi_Net
        self.transform=HiFi_Net._transform_image
        self.FENet=nn.DataParallel(get_seg_model(get_cfg_defaults()).to(self.device))
        self.SegNet=nn.DataParallel(NLCDetection().to(self.device))
        self.load_audit={}
        for name,model in [('HRNet',self.FENet),('NLCDetection',self.SegNet)]:
            path=self.root/'models/hifinet_hifi_ifdl'/name/'750001.pth';state=torch.load(path,map_location='cpu')['model']
            keys=model.load_state_dict(state,strict=True)
            self.load_audit[name]=dict(path=str(path),loaded_tensors=len(state),missing_keys=list(keys.missing_keys),unexpected_keys=list(keys.unexpected_keys),strict=True)
        center_path=self.repo/'center/radius_center.pth';center=torch.load(center_path,map_location='cpu')
        self.loss=IsolatingLossFunction(center['center'].to(self.device),center['radius'].to(self.device)).to(self.device)
        self.FENet.eval();self.SegNet.eval();self.loss.eval()
        self.native_class=HiFi_Net

    def infer(self,path):
        torch=self.torch
        with torch.no_grad():
            x=self.transform(None,str(path)).to(self.device)
            if tuple(x.shape)!=(1,3,256,256):raise ValueError('HiFi official transform did not yield RGB256')
            features=self.FENet(x);mask_features,*_=self.SegNet(features,x)
            _,score=self.loss.inference(mask_features)
            raw=score[0].detach().cpu().numpy().astype(np.float32).copy()
        return dict(native_raw=raw,native_binary=(raw>=2.3).astype(np.uint8),
                    input_size=[256,256],raw_kind='Euclidean feature distance from real-pixel hypersphere center;NOT probability',
                    official_threshold=dict(value=2.3,space='native_distance',operator='>='),
                    preprocessing='official imageio->PIL BICUBIC RGB256->float32/255;no ImageNet normalization',
                    forward_route='official FENet->NLCDetection mask1_fea->IsolatingLossFunction.inference',
                    probability=None)

    def verify_official(self,path,raw):
        torch=self.torch;native=self.native_class();captured={};original=native.LOSS_MAP.inference
        def capture(features):
            result=original(features);captured['raw']=result[1][0].detach().cpu().numpy().copy();return result
        native.LOSS_MAP.inference=capture
        with torch.no_grad():binary=native.localize(str(path))
        error=float(np.abs(captured['raw']-raw).max())
        if error>1e-5 or not np.array_equal(binary>0,raw>=2.3):raise ValueError('HiFi official forward/binary mismatch')
        return dict(official_visible_forward_compared=True,max_raw_abs_error=error,binary_exact_equal=True,extra_verification_forwards=1)


class OmniFDAdapter:
    def __init__(self,root,device='cuda:0'):
        import torch
        self.torch=torch;self.device=torch.device(device);self.root=Path(root);self.repo=self.root/'external/OmniFD'
        sys.path.insert(0,str(self.repo));os.chdir(self.repo)
        from mmengine.config import Config
        from mmengine.dataset import Compose
        from mmpretrain.utils import register_all_modules
        register_all_modules(init_default_scope=True)
        from mmpretrain.registry import MODELS
        from mmpretrain.models.omnifd.base import UnifiedDataSample
        self.Sample=UnifiedDataSample
        config=Config.fromfile(str(self.repo/'configs_omnifd/single/omnifd_swin-s_50k_forgerynet_spatial.py'))
        model_cfg=copy.deepcopy(config.model)
        # A complete fine-tuned checkpoint supplies every active tensor. Disable
        # redundant Omnivore initialization download, never skip active weights.
        model_cfg['backbone']['checkpoint_name']=None
        self.model=MODELS.build(dict(model_cfg,data_preprocessor=config.data_preprocessor)).to(self.device)
        checkpoint=self.root/'models/omnifd/omnifd_swin-s_50k_forgerynet.pth';payload=torch.load(checkpoint,map_location='cpu');state=payload.get('state_dict',payload)
        own=self.model.state_dict();missing=[key for key in own if key not in state]
        mismatch=[key for key in own if key in state and own[key].shape!=state[key].shape]
        unexpected=[key for key in state if key not in own]
        permitted=('head.decoder_modules.image.','head.decoder_modules.video.','head.decoder_modules.temporal.')
        if missing or mismatch or any(not key.startswith(permitted) for key in unexpected):
            raise ValueError('Omni active checkpoint mismatch:missing='+str(missing[:5])+' shapes='+str(mismatch[:5])+' unexpected='+str(unexpected[:5]))
        active={key:state[key] for key in own};self.model.load_state_dict(active,strict=True);self.model.eval()
        self.spatial=self.model.head.decoder_modules['spatial'];self.config=config
        from .reference_pipeline import without_ground_truth_loading
        self.pipeline=Compose(without_ground_truth_loading(config.test_pipeline))
        self.load_audit=dict(path=str(checkpoint),active_tensors=len(active),missing_keys=missing,shape_mismatch=mismatch,
                             ignored_inactive_head_keys=unexpected,strict_active_load=True,redundant_backbone_initialization_disabled=True)

    def infer(self,path):
        torch=self.torch
        # Official FaceCrop accepts [] as its no-annotation/full-frame fallback.
        # Business images have no publisher face_data; no guessed bbox is used.
        packed=self.pipeline(dict(img_path=str(path),face_data=[]))
        batch=self.model.data_preprocessor(dict(inputs=[packed['inputs']],data_samples=[packed['data_samples']]),training=False)
        x=batch['inputs']['data'][0];sample=batch['data_samples'][0][0]
        h,w=sample.metainfo['ori_shape'];input_h,input_w=x.shape[-2:]
        if tuple(x.shape)!=(1,3,224,224):raise ValueError('Official Omni spatial preprocessing shape differs from audited224')
        with torch.no_grad():
            features=self.model.backbone(x);features=self.model.neck(features,data_samples=[sample]);native=self.spatial(features,data_samples=[sample])
            native_raw=native[0,0].detach().cpu().numpy().astype(np.float32)
            input_logits=self.spatial.predict_by_feat(native,[sample.metainfo])
            output=self.spatial.postprocess_result(input_logits,[sample],task_name='spatial',image_metas=[sample.metainfo])
            mapped=output[0].tasks('spatial').seg_logits.data[0]
            raw=mapped.detach().cpu().numpy().astype(np.float32);prob=mapped.sigmoid().detach().cpu().numpy().astype(np.float32)
            binary=output[0].tasks('spatial').pred_sem_seg.data[0].detach().cpu().numpy().astype(np.uint8)
        if raw.shape!=(h,w):raise ValueError('Omni official postprocess did not restore original After')
        return dict(native_raw=native_raw,restored_raw=raw,native_binary=None,restored_binary=binary,input_size=[224,224],
                    raw_kind='single forgery-channel pre-sigmoid Logit',probability=prob,
                    official_threshold=dict(value=float(self.spatial.threshold),space='logit',operator='>',
                                            probability_equivalent=float(torch.sigmoid(torch.tensor(self.spatial.threshold)))),
                    preprocessing='official test_pipeline excluding LoadMaskAnnotations ONLY;FaceCrop empty/full-frame fallback;Resize224;PackImageInputs;official UnifiedDataPreprocessor BGR->RGB mean/std;backbone Im2Video(T=1)',
                    forward_route='official SwinTransformerOmni->Interaction->SpatialHead;predict_by_feat->postprocess_result',
                    bbox_policy='face_data=[];no guessed or Before-derived boxes;distribution differs from annotated face crops')
