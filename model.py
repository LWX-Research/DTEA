import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import to_2tuple, trunc_normal_

from .gcn_lib import STR
from .backbone.transformer.p2t import Block
from .backbone.transformer import load_transformer_backbone_model

class OverlapPatchEmbed(nn.Module):

    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W

class Decoder(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 skip_channels: int) -> None:
        super(Decoder, self).__init__()

        self.in_channels = in_channels + skip_channels
        self.patch_embedding = OverlapPatchEmbed(img_size=224,
                                                 patch_size=3,
                                                 stride=1,
                                                 in_chans=self.in_channels,
                                                 embed_dim=out_channels)
        self.block = Block(dim=out_channels, num_heads=1)
        self.d_convs = nn.ModuleList([nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=out_channels) for _ in range(4)])
        self.norm = nn.LayerNorm(out_channels)

    def forward(self, x, skip):
        B, _, _, _ = x.size()
        x = F.interpolate(x, size=skip.size()[2:], mode='bilinear', align_corners=True)
        x = torch.cat([x, skip], dim=1)
        x_global, H, W = self.patch_embedding(x)
        x_global = self.block(x_global, H, W, self.d_convs)
        x_global = self.norm(x_global)
        x_global = x_global.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x_global

class SegmentationHead(nn.Module):
    def __init__(self,
                 in_channel_list: List[int],
                 num_classes: int,
                 scale_factor: int) -> None:
        super(SegmentationHead, self).__init__()

        self.output_region_conv = nn.Sequential(
            nn.Conv2d(in_channel_list[3], num_classes, kernel_size=(1, 1), stride=(1, 1)),
            nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=True)
        )

    def forward(self, decoder_feature_list):
        region_stage4_output = self.output_region_conv(decoder_feature_list[3])
        return region_stage4_output

class EPG(nn.Module):
    def __init__(self,
                 in_channels: int,
                 num_selection_features: int = 64,
                 mu: float = 3.99,
                 epsilon: float = 0.3,
                 n_iters: int = 1) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_selection_features = num_selection_features
        self.mu = mu
        self.epsilon = epsilon
        self.n_iters = n_iters
        self.smoothness = 1e-6

        self.coupling_conv = nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False, groups=in_channels)

        self.attention_generator = nn.Sequential(
            nn.Conv2d(num_selection_features, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x_in):
        B, C, H, W = x_in.size()
        x_state = torch.sigmoid(x_in)
        x_for_attention = x_state.clone()
        for _ in range(self.n_iters):
            x_state = self.mu * x_state * (1 - x_state)
            x_state = (1 - self.epsilon) * x_state + self.epsilon * self.coupling_conv(x_state)
        entropy_map = -x_state * torch.log(x_state + self.smoothness)
        entropy_score = F.adaptive_avg_pool2d(entropy_map, 1).squeeze(-1).squeeze(-1)
        _, indices = torch.topk(entropy_score, self.num_selection_features, dim=1, largest=False)
        indices = indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        selected_features = torch.gather(x_for_attention, 1, indices)
        spatial_attention = self.attention_generator(selected_features)
        return x_in * spatial_attention

class SkipConnectionModule(nn.Module):
    def __init__(self, in_channel_list: List[int], skip_channel_list: List[int], num_graph_layers: int=1, top_k_channels: int=32) -> None:
        super(SkipConnectionModule, self).__init__()
        self.num_graph_layers = num_graph_layers
        self.top_k_channels = top_k_channels

        self.skip_feature_reduction1 = nn.Sequential(
            nn.Conv2d(in_channel_list[0], skip_channel_list[0], kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(skip_channel_list[0]),
            nn.ReLU(inplace=True)
        )
        self.skip_feature_reduction2 = nn.Sequential(
            nn.Conv2d(in_channel_list[1], skip_channel_list[1], kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(skip_channel_list[1]),
            nn.ReLU(inplace=True)
        )
        self.skip_feature_reduction3 = nn.Sequential(
            nn.Conv2d(in_channel_list[2], skip_channel_list[2], kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(skip_channel_list[2]),
            nn.ReLU(inplace=True)
        )
        self.skip_feature_reduction4 = nn.Sequential(
            nn.Conv2d(in_channel_list[3], skip_channel_list[3], kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(skip_channel_list[3]),
            nn.ReLU(inplace=True)
        )

        self.skip_feature_restore1 = nn.Conv2d(skip_channel_list[0], in_channel_list[0], kernel_size=1)
        self.skip_feature_restore2 = nn.Conv2d(skip_channel_list[1], in_channel_list[1], kernel_size=1)
        self.skip_feature_restore3 = nn.Conv2d(skip_channel_list[2], in_channel_list[2], kernel_size=1)
        self.skip_feature_restore4 = nn.Conv2d(skip_channel_list[3], in_channel_list[3], kernel_size=1)

        for layer_idx in range(num_graph_layers):
            graph_layer = STR(
                sum(skip_channel_list),
                drop_path=0.0,
                relative_pos=True,
            )
            context_attention_layer = EPG(in_channels=sum(skip_channel_list), num_selection_features=top_k_channels)
            setattr(self, f'graph_convolution_{layer_idx}', graph_layer)
            setattr(self, f'context_attention_layer_{layer_idx}', context_attention_layer)

    def forward(self, encoder_features):
        x1, x2, x3, x4 = encoder_features
        x1 = self.skip_feature_reduction1(x1)
        x2 = self.skip_feature_reduction2(x2)
        x3 = self.skip_feature_reduction3(x3)
        x4 = self.skip_feature_reduction4(x4)
        x1_ori, x2_ori, x3_ori, x4_ori = x1, x2, x3, x4
        _, C1, H1, W1 = x1.shape
        _, C2, H2, W2 = x2.shape
        _, C3, H3, W3 = x3.shape
        _, C4, H4, W4 = x4.shape
        x1 = F.interpolate(x1, size=(H4, W4), mode='bilinear', align_corners=True)
        x2 = F.interpolate(x2, size=(H4, W4), mode='bilinear', align_corners=True)
        x3 = F.interpolate(x3, size=(H4, W4), mode='bilinear', align_corners=True)
        x = torch.cat([x1, x2, x3, x4], dim=1)
        for layer_idx in range(self.num_graph_layers):
            graph_layer = getattr(self, f'graph_convolution_{layer_idx}')
            context_attention_layer = getattr(self, f'context_attention_layer_{layer_idx}')
            x = graph_layer(x)
            x = context_attention_layer(x)
        x1, x2, x3, x4 = torch.split(x, [C1, C2, C3, C4], dim=1)
        x1 = F.interpolate(x1, size=(H1, W1), mode='bilinear', align_corners=True)
        x2 = F.interpolate(x2, size=(H2, W2), mode='bilinear', align_corners=True)
        x3 = F.interpolate(x3, size=(H3, W3), mode='bilinear', align_corners=True)
        x4 = F.interpolate(x4, size=(H4, W4), mode='bilinear', align_corners=True)
        x1 = self.skip_feature_restore1(x1 + x1_ori)
        x2 = self.skip_feature_restore2(x2 + x2_ori)
        x3 = self.skip_feature_restore3(x3 + x3_ori)
        x4 = self.skip_feature_restore4(x4 + x4_ori)
        return [x1, x2, x3, x4]

class DTEA(nn.Module):
    def __init__(self,
                 num_channels: int=3,
                 num_classes: int=1,
                 num_graph_layers: int=1,
                 skip_channels: int=32,
                 top_k_channels: int=32,
                 transformer_backbone: str='p2t_small',
                 pretrained: bool=True) -> None:
        super(DTEA, self).__init__()
        if num_channels != 3:
            raise ValueError(f"Input image must have 3 channels, but got {num_channels}")
        self.num_classes = num_classes
        self.feature_encoding = load_transformer_backbone_model(backbone_name=transformer_backbone, pretrained=pretrained)
        self.feature_encoding.head = nn.Identity()
        in_channels = 512
        encoder_channel_list = [64, 128, 320, in_channels]
        skip_channel_list = [skip_channels for _ in range(len(encoder_channel_list))]
        decoder_filters = [256, 128, 64]
        scale_factor_list = [32, 16, 8, 4]

        self.skip_connection_module = SkipConnectionModule(
            encoder_channel_list,
            skip_channel_list,
            num_graph_layers,
            top_k_channels
        )
        self.decoder_stage1 = Decoder(
            in_channels=encoder_channel_list[3],
            out_channels=decoder_filters[0],
            skip_channels=encoder_channel_list[2]
        )
        self.decoder_stage2 = Decoder(
            in_channels=decoder_filters[0],
            out_channels=decoder_filters[1],
            skip_channels=encoder_channel_list[1]
        )
        self.decoder_stage3 = Decoder(
            in_channels=decoder_filters[1],
            out_channels=decoder_filters[2],
            skip_channels=encoder_channel_list[0]
        )
        self.segmentation_head = SegmentationHead(
            [encoder_channel_list[3], decoder_filters[0], decoder_filters[1], decoder_filters[2]],
            num_classes,
            scale_factor_list[3]
        )

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        features = self.feature_encoding.forward_feature(x)
        skip_features = self.skip_connection_module(features)
        decoder_stage1 = self.decoder_stage1(skip_features[3], skip_features[2])
        decoder_stage2 = self.decoder_stage2(decoder_stage1, skip_features[1])
        decoder_stage3 = self.decoder_stage3(decoder_stage2, skip_features[0])
        output = self.segmentation_head([skip_features[3], decoder_stage1, decoder_stage2, decoder_stage3])
        if self.num_classes == 1:
            output = torch.sigmoid(output)
        return output
