"""Raw RGB temporal encoder; no feature caches, pretrained weights or calibration.

Partial temporal channel exchange follows the TSM principle (Lin et al.,
ICCV 2019), https://github.com/mit-han-lab/temporal-shift-module.
The spatial network, two-crop input and temporal readout below are our compact
task-specific implementation, not an official TSM trajectory model.
"""
import torch
from torch import nn
from torch.nn import functional as F
from Model.modeling.bitrap_np import BiTraPNP


def temporal_shift(x):
    # [batch, observed time, channels, height, width]. No circular boundary.
    n = x.shape[2] // 8
    zero = torch.zeros_like(x[:, :1, :n])
    next_frame = torch.cat((x[:, 1:, :n], zero), dim=1)
    previous_frame = torch.cat((zero, x[:, :-1, n:2*n]), dim=1)
    return torch.cat((next_frame, previous_frame, x[:, :, 2*n:]), dim=2)


class SpatialBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False),
            nn.GroupNorm(8, cin), nn.SiLU(),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.GroupNorm(8, cout), nn.SiLU())
        self.residual = stride == 1 and cin == cout

    def forward(self, x):
        b, t = x.shape[:2]
        out = self.net(temporal_shift(x).flatten(0, 1)).unflatten(0, (b, t))
        return out + x if self.residual else out


class RawTemporalVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 5, 2, 2, bias=False),
                                  nn.GroupNorm(8, 24), nn.SiLU())
        self.blocks = nn.Sequential(SpatialBlock(24, 48, 2), SpatialBlock(48, 48, 1),
                                    SpatialBlock(48, 96, 2), SpatialBlock(96, 96, 1))
        # Preserve coarse spatial layout, rather than pool each frame to one pixel.
        self.project = nn.Sequential(nn.Linear(96*4*2, 128), nn.LayerNorm(128), nn.GELU())
        self.time1 = nn.Sequential(nn.Conv1d(128, 128, 3, padding=1, groups=128),
                                  nn.Conv1d(128, 128, 1), nn.GELU())
        self.time2 = nn.Sequential(nn.Conv1d(128, 128, 3, padding=2, dilation=2, groups=128),
                                  nn.Conv1d(128, 128, 1), nn.GELU())
        self.readout = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128))

    def forward(self, pixels):
        # [B, T, pedestrian/context, RGB, H, W]; shared CNN over the two views.
        b, t, views, c, h, w = pixels.shape
        if views != 2 or c != 3:
            raise ValueError('Expected two raw RGB crops per observed frame.')
        x = pixels.float().div(127.5).sub(1.0)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(b*views*t, c, h, w)
        x = self.stem(x).unflatten(0, (b*views, t))
        x = self.blocks(x)
        # Fixed 96px input -> 12x12 map. Ordinary non-overlapping pooling has
        # deterministic CUDA backward; adaptive pooling does not in torch 2.8.
        x = F.avg_pool2d(x.flatten(0, 1), kernel_size=(x.shape[-2]//2, x.shape[-1]//2))
        x = x.reshape(b, views, t, -1).permute(0, 2, 1, 3).flatten(2)
        x = self.project(x).transpose(1, 2)
        x = x + self.time1(x)
        x = x + self.time2(x)
        return self.readout(torch.cat((x.mean(-1), x[:, :, -1]), dim=-1))


class RawTSMTrajectory(BiTraPNP):
    def __init__(self, config, visual_bfloat16=True, no_rgb=False):
        if config.INIT_CKPT or config.MODEL.WITH_RGB or config.MODEL.RGB_BACKBONE_PRETRAINED:
            raise ValueError('Raw TSM must construct fresh weights without a legacy visual module.')
        if config.MODEL.DECODER_HEADS != 1 or config.MODEL.K != 20:
            raise ValueError('This experiment requires one shared decoder and K=20.')
        super().__init__(config.MODEL, dataset_name='JAAD')
        self.attribute_fusion = None
        self.visual = RawTemporalVision()
        # Concatenation lets the projection distinguish modalities. No bounded
        # visual residual, inference-only scale, reference centering or gate.
        self.motion_norm = nn.LayerNorm(256)
        self.attribute_norm = nn.LayerNorm(256)
        self.fusion = nn.Sequential(nn.Linear(256+128+256, 256), nn.GELU(),
                                    nn.Linear(256, 256))
        self.visual_bfloat16 = visual_bfloat16
        self.no_rgb = no_rgb

    def encoder(self, x, first_history_indices=None, scene_rgb=None,
                scene_feature=None, ped_attribute=None, scene_attribute=None,
                attribute_mask=None, **kwargs):
        if scene_feature is not None or first_history_indices is not None:
            raise ValueError('Only full observed JAAD histories and raw pixels are accepted.')
        motion, _ = self.encode_variable_length_seqs(x)
        if self.no_rgb:
            vision = x.new_zeros(len(x), 128)
        else:
            if scene_rgb is None:
                raise ValueError('Raw RGB is required.')
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                                enabled=self.visual_bfloat16 and x.is_cuda):
                vision = self.visual(scene_rgb)
            vision = vision.float()
        attributes = self.attributes_encoder(ped_attribute, scene_attribute, attribute_mask)
        if attributes is None:
            attributes = x.new_zeros(len(x), 256)
        else:
            attributes = self.attribute_norm(attributes)
            if attribute_mask is not None:
                attributes = attributes * attribute_mask.any(-1, keepdim=True)
        return self.fusion(torch.cat((self.motion_norm(motion[:, -1]), vision, attributes), -1))
