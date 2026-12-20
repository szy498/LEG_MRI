import torch
from torch import nn
from typing import Union, List, Tuple

from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from dynamic_network_architectures.initialization.weight_init import InitWeights_He


class AdditiveAttentionGate(nn.Module):
    """
    Additive attention gate (option B): BA feature is the gating signal and
    BT skip-fused feature is filtered spatially.
    """

    def __init__(self, bt_in_channels: int, ba_in_channels: int, conv_op: type):
        super().__init__()
        inter_channels = max(min(bt_in_channels, ba_in_channels) // 2, 1)

        self.theta_x = conv_op(bt_in_channels, inter_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.phi_g = conv_op(ba_in_channels, inter_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.psi = nn.Sequential(
            conv_op(inter_channels, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x_bt: torch.Tensor, g_ba: torch.Tensor) -> torch.Tensor:
        attn = self.psi(self.relu(self.theta_x(x_bt) + self.phi_g(g_ba)))
        return x_bt * attn


class DGANet(nn.Module):
    """
    Decoupled multi-scale GA-Net variant for nnUNetv2:
    - Shared nnUNet-style encoder
    - Dual decoders (BT/BA)
    - AG enabled only when skip comes from encoder stages in ag_encoder_stages
    - Other stages use direct torch.cat skip fusion
    """

    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: type,
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
        num_classes_bt: int,
        num_classes_ba: int = 3,
        n_conv_per_stage_decoder: Union[int, List[int], Tuple[int, ...]] = 1,
        conv_bias: bool = False,
        norm_op: type = None,
        norm_op_kwargs: dict = None,
        dropout_op: type = None,
        dropout_op_kwargs: dict = None,
        nonlin: type = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = True,
        ag_encoder_stages: Tuple[int, ...] = (3, 4),
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.num_stages = n_stages
        self.ag_encoder_stages = set(int(i) for i in ag_encoder_stages)
        self.inference_decoder = 'bt'

        self.encoder = PlainConvEncoder(
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_conv_per_stage,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            return_skips=True,
        )

        transpconv_op = get_matching_convtransp(conv_op)

        self.transpconvs_ba = nn.ModuleList()
        self.transpconvs_bt = nn.ModuleList()
        self.stages_ba = nn.ModuleList()
        self.stages_bt = nn.ModuleList()
        self.attn_gates = nn.ModuleList()
        self.seg_layers_ba = nn.ModuleList()
        self.seg_layers_bt = nn.ModuleList()

        for s in range(1, n_stages):
            in_features_below = features_per_stage[-s]
            skip_features = features_per_stage[-(s + 1)]
            stride_for_up = strides[-s]

            self.transpconvs_ba.append(
                transpconv_op(in_features_below, skip_features, stride_for_up, stride_for_up, bias=conv_bias)
            )
            self.transpconvs_bt.append(
                transpconv_op(in_features_below, skip_features, stride_for_up, stride_for_up, bias=conv_bias)
            )

            n_conv_here = (
                n_conv_per_stage_decoder[s - 1]
                if isinstance(n_conv_per_stage_decoder, (tuple, list))
                else n_conv_per_stage_decoder
            )

            self.stages_ba.append(
                StackedConvBlocks(
                    n_conv_here,
                    conv_op,
                    skip_features * 2,
                    skip_features,
                    kernel_sizes[-(s + 1)],
                    1,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin,
                    nonlin_kwargs,
                )
            )
            self.stages_bt.append(
                StackedConvBlocks(
                    n_conv_here,
                    conv_op,
                    skip_features * 2,
                    skip_features,
                    kernel_sizes[-(s + 1)],
                    1,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin,
                    nonlin_kwargs,
                )
            )

            self.attn_gates.append(
                AdditiveAttentionGate(bt_in_channels=skip_features * 2, ba_in_channels=skip_features, conv_op=conv_op)
            )

            self.seg_layers_bt.append(conv_op(skip_features, num_classes_bt, 1, 1, 0, bias=True))
            self.seg_layers_ba.append(conv_op(skip_features, num_classes_ba, 1, 1, 0, bias=True))

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)

    def forward(self, x: torch.Tensor):
        skips = self.encoder(x)

        x_bt = skips[-1]
        x_ba = skips[-1]

        seg_bt = []
        seg_ba = []

        for s in range(self.num_stages - 1):
            x_bt = self.transpconvs_bt[s](x_bt)
            x_ba = self.transpconvs_ba[s](x_ba)

            skip_feat = skips[-(s + 2)]
            skip_stage_idx = self.num_stages - (s + 2)

            x_bt_fused = torch.cat((x_bt, skip_feat), dim=1)
            x_ba = torch.cat((x_ba, skip_feat), dim=1)

            x_ba = self.stages_ba[s](x_ba)

            if skip_stage_idx in self.ag_encoder_stages:
                x_bt_fused = self.attn_gates[s](x_bt_fused, x_ba)

            x_bt = self.stages_bt[s](x_bt_fused)

            seg_bt.append(self.seg_layers_bt[s](x_bt))
            seg_ba.append(self.seg_layers_ba[s](x_ba))

        seg_bt = seg_bt[::-1]
        seg_ba = seg_ba[::-1]

        if not self.deep_supervision:
            if self.inference_decoder == 'ba':
                return seg_ba[0]
            if self.inference_decoder == 'both':
                return seg_bt[0], seg_ba[0]
            return seg_bt[0]

        return seg_bt, seg_ba
