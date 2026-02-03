import torch
from torch import nn
from torch.nn import functional as F

from timm.layers import DropPath, to_2tuple
from timm.models.vision_transformer import trunc_normal_
from mmdet.models.builder import BACKBONES
from mmdet.utils import get_root_logger

# ================= Helper Functions & Blocks (Synced with model/acmnet.py) =================
def get_conv2d(in_channels, 
               out_channels, 
               kernel_size, 
               stride, 
               padding, 
               dilation, 
               groups, 
               bias,
               attempt_use_lk_impl=True):
    
    kernel_size = to_2tuple(kernel_size)
    if padding is None:
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
    else:
        padding = to_2tuple(padding)
    need_large_impl = kernel_size[0] == kernel_size[1] and kernel_size[0] > 7 and padding == (kernel_size[0] // 2, kernel_size[1] // 2)

    if attempt_use_lk_impl and need_large_impl:
        # Check if CUDA is available, as iGEMM is a CUDA extension
        if not torch.cuda.is_available():
            attempt_use_lk_impl = False
        else:
            try:
                from depthwise_conv2d_implicit_gemm import DepthWiseConv2dImplicitGEMM # type: ignore
            except:
                DepthWiseConv2dImplicitGEMM = None
            
            if DepthWiseConv2dImplicitGEMM is not None and need_large_impl and in_channels == out_channels \
                    and out_channels == groups and stride == 1 and dilation == 1:
                return DepthWiseConv2dImplicitGEMM(in_channels, kernel_size, bias=bias)
    
    return nn.Conv2d(in_channels, out_channels, 
                     kernel_size=kernel_size, 
                     stride=stride,
                     padding=padding, 
                     dilation=dilation, 
                     groups=groups, 
                     bias=bias)

def fuse_bn(conv, bn):
    conv_bias = 0 if conv.bias is None else conv.bias
    std = (bn.running_var + bn.eps).sqrt()
    return conv.weight * (bn.weight / std).reshape(-1, 1, 1, 1), bn.bias + (conv_bias - bn.running_mean) * bn.weight / std

def convert_dilated_to_nondilated(kernel, dilate_rate):
    identity_kernel = torch.ones((1, 1, 1, 1)).to(kernel.device)
    if kernel.size(1) == 1:
        #   This is a DW kernel
        dilated = F.conv_transpose2d(kernel, identity_kernel, stride=dilate_rate)
        return dilated
    else:
        #   This is a dense or group-wise (but not DW) kernel
        slices = []
        for i in range(kernel.size(1)):
            dilated = F.conv_transpose2d(kernel[:,i:i+1,:,:], identity_kernel, stride=dilate_rate)
            slices.append(dilated)
        return torch.cat(slices, dim=1)

def merge_dilated_into_large_kernel(large_kernel, dilated_kernel, dilated_r):
    large_k = large_kernel.size(2)
    dilated_k = dilated_kernel.size(2)
    equivalent_kernel_size = dilated_r * (dilated_k - 1) + 1
    equivalent_kernel = convert_dilated_to_nondilated(dilated_kernel, dilated_r)
    rows_to_pad = large_k // 2 - equivalent_kernel_size // 2
    merged_kernel = large_kernel + F.pad(equivalent_kernel, [rows_to_pad] * 4)
    return merged_kernel

class DilatedReparamBlock(nn.Module):
    """
    Dilated Reparam Block proposed in UniRepLKNet (https://github.com/AILab-CVC/UniRepLKNet)
    """
    def __init__(self, channels, kernel_size, deploy, use_sync_bn=False, attempt_use_lk_impl=True):
        super().__init__()
        self.lk_origin = get_conv2d(channels, channels, kernel_size, stride=1,
                                    padding=kernel_size//2, dilation=1, groups=channels, bias=deploy,
                                    attempt_use_lk_impl=attempt_use_lk_impl)
        self.attempt_use_lk_impl = attempt_use_lk_impl

        #   Default settings. We did not tune them carefully. Different settings may work better.
        if kernel_size == 13:
            self.kernel_sizes = [7, 13, 7, 3, 3, 3]
            self.dilates = [1, 1, 2, 3, 4, 5]
        elif kernel_size == 11:
            self.kernel_sizes = [7, 11, 5, 3, 3, 3]
            self.dilates = [1, 1, 2, 3, 4, 5]
        elif kernel_size == 9:
            self.kernel_sizes = [5, 9, 5, 3, 3]
            self.dilates = [1, 1, 2, 3, 4]
        elif kernel_size == 7:
            self.kernel_sizes = [7, 3, 3, 3]
            self.dilates = [1, 1, 2, 3]
        elif kernel_size == 5:
            self.kernel_sizes = [5, 3]
            self.dilates = [1, 2]
        else:
            raise ValueError('Dilated Reparam Block requires kernel_size >= 5')

        if not deploy:
            self.origin_bn = nn.BatchNorm2d(channels)
            for k, r in zip(self.kernel_sizes, self.dilates):
                self.__setattr__('dil_conv_k{}_{}'.format(k, r),
                                 nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=k, stride=1,
                                           padding=(r * (k - 1) + 1) // 2, dilation=r, groups=channels,
                                           bias=False))
                self.__setattr__('dil_bn_k{}_{}'.format(k, r), nn.BatchNorm2d(channels))

    def forward(self, x):
        if not hasattr(self, 'origin_bn'): # deploy mode
            return self.lk_origin(x)
        out = self.origin_bn(self.lk_origin(x))
        for k, r in zip(self.kernel_sizes, self.dilates):
            conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
            bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
            out = out + bn(conv(x))
        return out

    def merge_dilated_branches(self):
        if hasattr(self, 'origin_bn'):
            origin_k, origin_b = fuse_bn(self.lk_origin, self.origin_bn)
            for k, r in zip(self.kernel_sizes, self.dilates):
                conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
                bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
                branch_k, branch_b = fuse_bn(conv, bn)
                origin_k = merge_dilated_into_large_kernel(origin_k, branch_k, r)
                origin_b += branch_b
            merged_conv = get_conv2d(origin_k.size(0), origin_k.size(0), origin_k.size(2), stride=1,
                                    padding=origin_k.size(2)//2, dilation=1, groups=origin_k.size(0), bias=True,
                                    attempt_use_lk_impl=self.attempt_use_lk_impl)
            merged_conv.weight.data = origin_k
            merged_conv.bias.data = origin_b
            self.lk_origin = merged_conv
            self.__delattr__('origin_bn')
            for k, r in zip(self.kernel_sizes, self.dilates):
                self.__delattr__('dil_conv_k{}_{}'.format(k, r))
                self.__delattr__('dil_bn_k{}_{}'.format(k, r))

class Conv2d_BN(nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1):
        super().__init__()
        self.add_module('c', get_conv2d(
            a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module('bn', nn.BatchNorm2d(b))
        nn.init.constant_(self.bn.weight, bn_weight_init)
        nn.init.constant_(self.bn.bias, 0)

    @torch.no_grad()
    def fuse(self):
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps)**0.5
        w = c.weight * w[:, None, None, None]
        b = bn.bias - bn.running_mean * bn.weight / \
            (bn.running_var + bn.eps)**0.5
        m = nn.Conv2d(w.size(1) * self.c.groups, w.size(
            0), w.shape[2:], stride=self.c.stride, padding=self.c.padding, dilation=self.c.dilation, groups=self.c.groups,
            device=c.weight.device)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m

class BN_Linear(nn.Sequential):
    def __init__(self, a, b, bias=True, std=0.02):
        super().__init__()
        self.add_module('bn', nn.BatchNorm1d(a))
        self.add_module('l', nn.Linear(a, b, bias=bias))
        trunc_normal_(self.l.weight, std=std)
        if bias:
            nn.init.constant_(self.l.bias, 0)

    @torch.no_grad()
    def fuse(self):
        bn, l = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps)**0.5
        b = bn.bias - self.bn.running_mean * \
            self.bn.weight / (bn.running_var + bn.eps)**0.5
        w = l.weight * w[None, :]
        if l.bias is None:
            b = b @ self.l.weight.T
        else:
            b = (l.weight @ b[:, None]).view(-1) + self.l.bias
        m = nn.Linear(w.size(1), w.size(0), device=l.weight.device)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m

class Mlp(nn.Module):
    def __init__(self, dim, hidden_features=None, act_layer=nn.ReLU):
        super().__init__()
        hidden_features = hidden_features or dim
        self.fc1 = Conv2d_BN(dim, hidden_features, 1)
        self.act = act_layer()
        self.fc2 = Conv2d_BN(hidden_features, dim, 1, bn_weight_init=0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x

class FFNBlock(nn.Module):
    def __init__(self, dim, kernel_sizes=[7], expand_ratio=3., drop_path=0., deploy=False, use_igemm=True, use_checkpoint=False):
        super().__init__()
        hidden_features = int(dim * expand_ratio)
        self.spatial = RepVGGDW(dim)
        self.mlp = Mlp(dim, hidden_features)
        self.gate = nn.Sequential(
            # RepDWConv(dim, kernel_sizes=kernel_sizes),
            DilatedReparamBlock(dim, max(kernel_sizes), deploy=deploy, attempt_use_lk_impl=use_igemm),
            nn.BatchNorm2d(dim),
            Conv2d_BN(dim, hidden_features, 1),
            nn.SiLU(),
        )
        self.value = nn.Sequential(
            Conv2d_BN(dim, hidden_features, 1),
            RepVGGDW(hidden_features),
            # Conv2d_BN(hidden_features, hidden_features, 3, 1, 1, 1, groups=hidden_features),
        )
        self.fc = Conv2d_BN(hidden_features, dim, 1, bn_weight_init=0)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.use_checkpoint = use_checkpoint

    def forward(self, x):
        def _inner_forward(x):
            x = self.spatial(x)
            x = x + self.drop_path(self.mlp(x))
            g = self.gate(x)
            v = self.value(x)
            x = x + self.drop_path(self.fc(g * v))
            return x

        if self.use_checkpoint and x.requires_grad:
            return torch.utils.checkpoint.checkpoint(_inner_forward, x)
        else:
            return _inner_forward(x)

class RepVGGDW(nn.Module):
    def __init__(self, ed) -> None:
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = Conv2d_BN(ed, ed, 1, 1, 0, groups=ed)
        self.dim = ed
    
    def forward(self, x):
        return self.conv(x) + self.conv1(x) + x
    
    @torch.no_grad()
    def fuse(self):
        conv = self.conv.fuse()
        conv1 = self.conv1.fuse()
        
        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias
        
        conv1_w = F.pad(conv1_w, [1,1,1,1])

        identity = F.pad(torch.ones(conv1_w.shape[0], conv1_w.shape[1], 1, 1, device=conv1_w.device), [1,1,1,1])

        final_conv_w = conv_w + conv1_w + identity
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)
        return conv

class RepDWConv(torch.nn.Module):
    """
    Reparamerizable Depthwise Convolutional Layer
    """
    def __init__(self, ed, kernel_sizes=[3]):
        super().__init__()
        self.dim = ed
        self.kernel_sizes = kernel_sizes

        self.kernel_sizes = sorted(kernel_sizes)
        self.max_k = self.kernel_sizes[-1]
        for k in self.kernel_sizes:
            padding = k // 2
            self.add_module(f'conv_k{k}', Conv2d_BN(ed, ed, k, 1, padding, groups=ed))
        
    def forward(self, x):
        out = 0
        for k in self.kernel_sizes:
            conv = getattr(self, f'conv_k{k}')
            out = out + conv(x)
        return out + x
    
    @torch.no_grad()
    def fuse(self):
        max_conv_branch = getattr(self, f'conv_k{self.max_k}')
        fused_conv = max_conv_branch.fuse()
        final_conv_w = fused_conv.weight
        final_conv_b = fused_conv.bias
        
        for k in self.kernel_sizes[:-1]:
            branch = getattr(self, f'conv_k{k}')
            fused_branch = branch.fuse()
            w = fused_branch.weight
            b = fused_branch.bias
            
            pad = (self.max_k - k) // 2
            w_padded = F.pad(w, [pad, pad, pad, pad])
            
            final_conv_w += w_padded
            final_conv_b += b
            
        fused_conv.weight.data.copy_(final_conv_w)
        fused_conv.bias.data.copy_(final_conv_b)
        return fused_conv

class Block(nn.Module):
    def __init__(self, dim, kernel_sizes=[7], expand_ratio=3., drop_path=0., deploy=False, use_igemm=True,):
        super().__init__()
        hidden_features = int(dim * expand_ratio)

        self.spatial = RepVGGDW(dim)
        self.gate = nn.Sequential(
            # RepDWConv(dim, kernel_sizes=kernel_sizes),
            DilatedReparamBlock(dim, max(kernel_sizes), deploy=deploy, attempt_use_lk_impl=use_igemm),
            nn.BatchNorm2d(dim),
            Conv2d_BN(dim, hidden_features, 1),
            nn.SiLU(),
        )
        self.value = nn.Sequential(
            Conv2d_BN(dim, hidden_features, 1),
            RepVGGDW(hidden_features),
            # Conv2d_BN(hidden_features, hidden_features, 3, 1, 1, 1, groups=hidden_features),
        )
        self.fc = Conv2d_BN(hidden_features, dim, 1, bn_weight_init=0)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        x = self.spatial(x)
        g = self.gate(x)
        v = self.value(x)
        x = x + self.drop_path(self.fc(g * v))
        return x

# @torch.compile()
class ACMNet(nn.Module):
    def __init__(self, img_size=224,
                 in_chans=3,
                 num_classes=1000,
                 embed_dim=[64, 128, 192],
                 depth=[1, 2, 3],
                 kernel_sizes=[[3, 5, 7], [3, 5, 7], [3, 5, 7]],
                 expand_ratio=[2, 2, 2],
                 drop_path=0.,
                 deploy=False,
                 use_igemm=False,
                 distillation=False,
                 out_indices=(0, 1, 2),
                 frozen_stages=0,
                 pretrained=None,
                 use_checkpoint=False,
                 **kwargs):
        super().__init__()

        self.patch_embed = nn.Sequential(Conv2d_BN(in_chans, embed_dim[0] // 4, 3, 2, 1), nn.ReLU(),
                                Conv2d_BN(embed_dim[0] // 4, embed_dim[0] // 4, 3, 1, 1), nn.ReLU(),
                                Conv2d_BN(embed_dim[0] // 4, embed_dim[0] // 2, 3, 2, 1), nn.ReLU(),
                                Conv2d_BN(embed_dim[0] // 2, embed_dim[0] // 2, 3, 1, 1), nn.ReLU(),
                                Conv2d_BN(embed_dim[0] // 2, embed_dim[0], 3, 2, 1),
                           )

        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path, sum(depth))]

        # Stage 1
        self.stage1 = nn.Sequential()
        for d in range(depth[0]):
            self.stage1.append(Block(kernel_sizes=kernel_sizes[0], dim=embed_dim[0], expand_ratio=expand_ratio[0],
                                     deploy=deploy, use_igemm=use_igemm, drop_path=dpr[d]))
        self.ds1 = nn.Sequential(
            Conv2d_BN(embed_dim[0], embed_dim[1], ks=3, stride=2, pad=1)
        )

        # Stage 2
        self.stage2 = nn.Sequential()
        for d in range(depth[1]):
            self.stage2.append(Block(kernel_sizes=kernel_sizes[1], dim=embed_dim[1], expand_ratio=expand_ratio[1],
                                     deploy=deploy, use_igemm=use_igemm, drop_path=dpr[depth[0] + d]))
        self.ds2 = nn.Sequential(
            Conv2d_BN(embed_dim[1], embed_dim[2], ks=3, stride=2, pad=1)
        )

        # Stage 3
        self.stage3 = nn.Sequential()
        for d in range(depth[2]):
            self.stage3.append(FFNBlock(kernel_sizes=kernel_sizes[2], dim=embed_dim[2], expand_ratio=expand_ratio[2],
                                     deploy=deploy, use_igemm=use_igemm, drop_path=dpr[depth[0] + depth[1] + d], use_checkpoint=use_checkpoint))

        # self.head = BN_Linear(embed_dim[-1], num_classes) if num_classes > 0 else nn.Identity()
        # self.distillation = distillation
        # if distillation:
        #     self.head_dist = BN_Linear(embed_dim[-1], num_classes) if num_classes > 0 else nn.Identity()
            
        self.num_classes = num_classes
        self.num_features = embed_dim[-1]
        
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        
        self._freeze_stages()
        if pretrained is not None:
             self.init_weights(pretrained)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False
        
        # Optionally freeze stage1, stage2 based on integer value of frozen_stages
        # MMDetection often assumes 1 means freeze stem and stage 1.
        if self.frozen_stages >= 1:
            self.stage1.eval()
            for param in self.stage1.parameters():
                param.requires_grad = False
            self.ds1.eval()
            for param in self.ds1.parameters():
                param.requires_grad = False
        
        if self.frozen_stages >= 2:
            self.stage2.eval()
            for param in self.stage2.parameters():
                param.requires_grad = False
            self.ds2.eval()
            for param in self.ds2.parameters():
                param.requires_grad = False

    def init_weights(self, pretrained=None):
        if isinstance(pretrained, str):
            logger = get_root_logger()
            import argparse
            try:
                # Fix for PyTorch 2.6+ weights_only=True default
                torch.serialization.add_safe_globals([argparse.Namespace])
            except AttributeError:
                pass
            
            # Use weights_only=False to support loaded dictionary contained in checkpoint
            checkpoint = torch.load(pretrained, map_location='cpu', weights_only=False)
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
            
            # Filter out head keys to avoid shape mismatch (e.g. 1000 classes vs 80 classes)
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith('head') and not k.startswith('head_dist')}
            
            # Load state dict
            msg = self.load_state_dict(state_dict, strict=False)
            logger.info(f'Loaded backbone weights from {pretrained}')
            logger.info(f'Missing keys: {msg.missing_keys}')

    @torch.jit.ignore
    def no_weight_decay(self):
        return {}

    def forward(self, x):
        x = self.patch_embed(x)
        outs = []

        x = self.stage1(x)
        if 0 in self.out_indices:
            outs.append(x)
        x = self.ds1(x)

        x = self.stage2(x)
        if 1 in self.out_indices:
            outs.append(x)
        x = self.ds2(x)
        
        x = self.stage3(x)
        if 2 in self.out_indices:
            outs.append(x)
        
        # Original forward continues to head, but for backbone we stop here
        return tuple(outs)


@BACKBONES.register_module()
class acmnet_t(ACMNet):
    def __init__(self, **kwargs):
        _kwargs = dict(
                  img_size=224,
                  embed_dim=[128, 224, 320],
                  depth=[1, 2, 5],
                  expand_ratio=[2, 2, 2],
                  drop_path=0.,
        )
        _kwargs.update(kwargs)
        super().__init__(**_kwargs)

@BACKBONES.register_module()
class acmnet_s(ACMNet):
    def __init__(self, **kwargs):
        _kwargs = dict(
                  img_size=224,
                  embed_dim=[192, 288, 384],
                  depth=[1, 2, 6],
                  expand_ratio=[2, 2, 2],
                  drop_path=0.05,
                  use_checkpoint=True,
        )
        _kwargs.update(kwargs)
        super().__init__(**_kwargs)

@BACKBONES.register_module()
class acmnet_b(ACMNet):
    def __init__(self, **kwargs):
        _kwargs = dict(
                  img_size=224,
                  embed_dim=[256, 352, 448],
                  depth=[1, 3, 7],
                  expand_ratio=[2, 2, 2],
                  drop_path=0.1,
        )
        _kwargs.update(kwargs)
        super().__init__(**_kwargs)