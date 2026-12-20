"""Seven-stage DFA with the official 3D TransUNet bottleneck and unchanged BT/BA paths."""
import copy
import os
import pydoc
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from custom_dga_net import DGANet

PRETRAINED = Path(os.environ.get("LEG_MRI_TRANSUNET_PRETRAINED", "R50+ViT-B_16.npz"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor/3D-TransUNet-main"))
from nn_transunet.networks.vit_modeling import Transformer, CONFIGS


class TransUNetSharedEncoder(nn.Module):
    """CNN skips stay aligned; both decoders receive the same transformed bottleneck."""
    def __init__(self, cnn, patch_size, strides, channels, pretrained):
        super().__init__()
        self.cnn = cnn
        config = copy.deepcopy(CONFIGS["R50-ViT-B_16"])
        config.transformer.num_layers = 12
        config.hidden_size = 768
        config.transformer.mlp_dim = 3072
        config.transformer.num_heads = 12
        grid = (np.asarray(patch_size) // np.prod(np.asarray(strides), axis=0)).tolist()
        self.grid = grid
        self.transformer = Transformer(config, feat_size=grid, vis=False,
                                       feat_channels=channels, use_layer_scale=True)
        self.conv_more = nn.Conv3d(768, channels, 1)
        if pretrained:
            with np.load(PRETRAINED) as weights:
                self.transformer.load_from(weights)

    def forward(self, x):
        skips = self.cnn(x)
        transformed, _ = self.transformer(skips[-1])
        return list(skips[:-1]) + [self.conv_more(transformed)]


class FormalDFA(DGANet):
    def forward(self, x):
        out = super().forward(x)
        return out[0] if self.deep_supervision and not self.training else out


class FormalBT(DGANet):
    def forward(self, x):
        skips = self.encoder(x)
        x = skips[-1]
        outputs = []
        for level in range(self.num_stages - 1):
            x = self.transpconvs_bt[level](x)
            x = self.stages_bt[level](torch.cat((x, skips[-(level + 2)]), dim=1))
            outputs.append(self.seg_layers_bt[level](x))
        return outputs[::-1] if self.deep_supervision else outputs[-1]


def build_dfa(configuration, channels, classes, deep_supervision=True,
              transformer=True, auxiliary=True, gates=True, pretrained=True):
    arch = copy.deepcopy(configuration.network_arch_init_kwargs)
    for key in configuration.network_arch_init_kwargs_req_import:
        if arch[key] is not None:
            arch[key] = pydoc.locate(arch[key])
    arch.pop("num_classes", None)
    cls = FormalDFA if auxiliary else FormalBT
    network = cls(input_channels=channels, num_classes_bt=classes, num_classes_ba=3,
                  deep_supervision=deep_supervision, ag_encoder_stages=(3, 4) if gates else (), **arch)
    network.apply(InitWeights_He(1e-2))
    if not auxiliary:
        # Initialize common paths in exactly the same RNG order as the full DFA.
        del network.transpconvs_ba, network.stages_ba, network.attn_gates, network.seg_layers_ba
    if transformer:
        # Attach after CNN initialization, so ImageNet transformer weights remain intact.
        network.encoder = TransUNetSharedEncoder(network.encoder, configuration.patch_size,
            arch["strides"], arch["features_per_stage"][-1], pretrained and deep_supervision)
    return network


def build_official_transunet(configuration, channels, classes, deep_supervision=True):
    from nn_transunet.networks.transunet3d_model import Generic_TransUNet_max_ppbp

    arch = configuration.network_arch_init_kwargs
    CONFIGS["R50-ViT-B_16"].pretrained_path = str(PRETRAINED)
    network = Generic_TransUNet_max_ppbp(
        input_channels=channels, base_num_features=32, num_classes=classes,
        num_pool=len(arch["strides"]) - 1, num_conv_per_stage=2, feat_map_mul_on_downscale=2,
        conv_op=nn.Conv3d, norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=nn.Dropout3d, dropout_op_kwargs={"p": 0, "inplace": True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
        deep_supervision=True, final_nonlin=nn.Identity(),
        pool_op_kernel_sizes=arch["strides"][1:], conv_kernel_sizes=arch["kernel_sizes"],
        convolutional_pooling=True, convolutional_upsampling=True, max_num_features=320,
        patch_size=configuration.patch_size, is_max=False, is_max_hungarian=False,
        is_max_bottleneck_transformer=True, vit_depth=12, vit_hidden_size=768,
        vit_mlp_dim=3072, vit_num_heads=12, vit_layer_scale=True,
        is_vit_pretrain=deep_supervision)
    network._deep_supervision = deep_supervision
    return network
