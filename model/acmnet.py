import torch
from torch import nn
from torch.nn import functional as F

from timm.layers import DropPath, to_2tuple
from timm.models.vision_transformer import trunc_normal_
from timm.models.registry import register_model
from timm.models.helpers import build_model_with_cfg
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

default_cfgs = {
    "acmnet_t": {"url": "", "num_classes": 1000, "input_size": (3, 224, 224), "pool_size": (1, 1),
               "crop_pct": .9, "interpolation": "bicubic", "mean": IMAGENET_DEFAULT_MEAN, "std": IMAGENET_DEFAULT_STD},
    "acmnet_s": {"url": "", "num_classes": 1000, "input_size": (3, 224, 224), "pool_size": (1, 1),
               "crop_pct": .9, "interpolation": "bicubic", "mean": IMAGENET_DEFAULT_MEAN, "std": IMAGENET_DEFAULT_STD},
    "acmnet_b": {"url": "", "num_classes": 1000, "input_size": (3, 224, 224), "pool_size": (1, 1),
               "crop_pct": .9, "interpolation": "bicubic", "mean": IMAGENET_DEFAULT_MEAN, "std": IMAGENET_DEFAULT_STD},
    "acmnet_t_distill": {"url": "", "num_classes": 1000, "input_size": (3, 224, 224), "pool_size": (1, 1),
               "crop_pct": .9, "interpolation": "bicubic", "mean": IMAGENET_DEFAULT_MEAN, "std": IMAGENET_DEFAULT_STD},
    "acmnet_s_distill": {"url": "", "num_classes": 1000, "input_size": (3, 224, 224), "pool_size": (1, 1),
               "crop_pct": .9, "interpolation": "bicubic", "mean": IMAGENET_DEFAULT_MEAN, "std": IMAGENET_DEFAULT_STD},
    "acmnet_b_distill": {"url": "", "num_classes": 1000, "input_size": (3, 224, 224), "pool_size": (1, 1),
               "crop_pct": .9, "interpolation": "bicubic", "mean": IMAGENET_DEFAULT_MEAN, "std": IMAGENET_DEFAULT_STD},
}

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
    Dilated Reparam Block adapted from UniRepLKNet (https://github.com/AILab-CVC/UniRepLKNet)
    """
    def __init__(self, channels, kernel_size, deploy, attempt_use_lk_impl=True):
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
        elif kernel_size == 3:
            self.kernel_sizes = [3]
            self.dilates = [1]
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
    def __init__(self, dim, kernel_sizes=[7], expand_ratio=3., drop_path=0., deploy=False, use_igemm=True):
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

    def forward(self, x):
        x = self.spatial(x)
        x = x + self.drop_path(self.mlp(x))
        g = self.gate(x)
        v = self.value(x)
        x = x + self.drop_path(self.fc(g * v))
        return x

class RepVGGDW(nn.Module):
    def __init__(self, ed) -> None:
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = Conv2d_BN(ed, ed, 1, 1, 0, groups=ed)
        self.dim = ed
    
    def forward(self, x):
        if hasattr(self, 'conv1'):
            return self.conv(x) + self.conv1(x) + x
        return self.conv(x)

    @torch.no_grad()
    def switch_to_deploy(self):
        if hasattr(self, 'conv1'):
            conv_fused = self.fuse()
            self.conv = conv_fused
            del self.conv1
    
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
    def __init__(self,
                 in_chans=3,
                 num_classes=1000,
                 embed_dim=[64, 128, 192],
                 depth=[1, 2, 3],
                 kernel_sizes=[[7], [7], [7]],
                 expand_ratio=[2, 2, 2],
                 drop_path=0.,
                 deploy=False,
                 use_igemm=False,
                 distillation=False,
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
                                     deploy=deploy, use_igemm=use_igemm, drop_path=dpr[depth[0] + depth[1] + d]))

        self.head = BN_Linear(embed_dim[-1], num_classes) if num_classes > 0 else nn.Identity()
        self.distillation = distillation
        if distillation:
            self.head_dist = BN_Linear(embed_dim[-1], num_classes) if num_classes > 0 else nn.Identity()
            
        self.num_classes = num_classes
        self.num_features = embed_dim[-1]

    @torch.jit.ignore
    def no_weight_decay(self):
        return {}
    
    @torch.no_grad()
    def switch_to_deploy(self):
        for name, m in self.named_modules():
            if isinstance(m, DilatedReparamBlock):
                m.merge_dilated_branches()
            elif isinstance(m, RepVGGDW):
                m.switch_to_deploy()
            
        for name, m in self.named_modules():
             for child_name, child in m.named_children():
                 if isinstance(child, Conv2d_BN):
                     fused = child.fuse()
                     setattr(m, child_name, fused)
                 elif isinstance(child, BN_Linear):
                     fused = child.fuse()
                     setattr(m, child_name, fused)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.stage1(x)
        x = self.ds1(x)
        x = self.stage2(x)
        x = self.ds2(x)
        x = self.stage3(x)
        
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        if self.distillation:
            x = self.head(x), self.head_dist(x)
            if not self.training:
                x = (x[0] + x[1]) / 2
        else:
            x = self.head(x)
        return x


def _create_acmnet(variant, pretrained=False, **kwargs):
    model = build_model_with_cfg(
        ACMNet,
        variant,
        pretrained,
        default_cfg=default_cfgs[variant],
        **kwargs,
    )
    return model

@register_model
def acmnet_t(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    model = _create_acmnet("acmnet_t" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes, 
                  distillation=distillation, 
                  embed_dim=[128, 224, 320],
                  depth=[1, 2, 5],
                  expand_ratio=[2, 2, 2],
                  drop_path=0.,
                  )
    return model

@register_model
def acmnet_s(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    model = _create_acmnet("acmnet_s" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes, 
                  distillation=distillation,
                  embed_dim=[192, 288, 384],
                  depth=[1, 2, 6],
                  expand_ratio=[2, 2, 2],
                  drop_path=0.05,
                  )
    return model

@register_model
def acmnet_b(num_classes=1000, distillation=False, pretrained=False, **kwargs):
    model = _create_acmnet("acmnet_b" + ("_distill" if distillation else ""),
                  pretrained=pretrained,
                  num_classes=num_classes, 
                  distillation=distillation,
                  embed_dim=[256, 352, 448],
                  depth=[1, 3, 7],
                  expand_ratio=[2, 2, 2],
                  drop_path=0.1,
                  )
    return model

@register_model
def egonet_t_distill(**kwargs):
    kwargs["distillation"] = True
    return acmnet_t(**kwargs)

@register_model
def egonet_s_distill(**kwargs):
    kwargs["distillation"] = True
    return acmnet_s(**kwargs)

@register_model
def acmnet_b_distill(**kwargs):
    kwargs["distillation"] = True
    return acmnet_b(**kwargs)