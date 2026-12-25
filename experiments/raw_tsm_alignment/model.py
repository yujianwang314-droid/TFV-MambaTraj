"""Three explicit factors on R: alignment A, clip-consistent noise N, endpoint L.

No pretrained weights or old trained checkpoints. The decoder is unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F
from experiments.raw_tsm_e2e.model import RawTemporalVision
from experiments.raw_tsm_overnight.model import OvernightTrajectory


RECIPES = ('R', 'A', 'N', 'L', 'AN', 'AL', 'NL', 'ANL')


class AlignedVision(RawTemporalVision):
    def __init__(self, initial_visual):
        super().__init__()
        # Copy ONLY the randomly initialized CNN from this same constructor.
        # This makes the common weights comparable; no file/checkpoint is read.
        self.load_state_dict(initial_visual.state_dict(), strict=True)
        self.geometry_query = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.LayerNorm(32))
        self.spatial_key = nn.Linear(96, 32, bias=False)
        self.spatial_position = nn.Parameter(torch.randn(8, 32)*.02)
        self.temporal_key = nn.Linear(128, 32, bias=False)
        self.uniform_attention = False  # Diagnostic only, never enabled by training.

    def forward(self, pixels, observed):
        b, t, views, c, h, w = pixels.shape
        assert t == 15 and views == 2 and c == 3
        x = pixels.float().div(127.5).sub(1.)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(b*views*t, c, h, w)
        x = self.blocks(self.stem(x).unflatten(0, (b*views, t)))
        x = F.avg_pool2d(x.flatten(0, 1), (x.shape[-2]//2, x.shape[-1]//2))
        # Eight spatial tokens: two observed crops, each with a 2x2 grid.
        grid = x.reshape(b, views, t, 96, 4).permute(0, 2, 1, 4, 3)
        tokens = grid.flatten(2, 3)
        velocity = torch.cat((torch.zeros_like(observed[:, :1]),
                              (observed[:, 1:]-observed[:, :-1])*30.), 1)
        query = self.geometry_query(torch.cat((observed, velocity), -1))
        if self.uniform_attention:
            spatial = tokens.new_full((b, t, 8), 1./8.)
        else:
            keys = self.spatial_key(tokens) + self.spatial_position[None, None]
            spatial = ((keys*query[:, :, None]).sum(-1)/(32.**.5)).softmax(-1)
        # Position and geometry affect weights ONLY, not the value stream.
        weighted = tokens*(spatial[..., None]*8.)
        flattened = weighted.reshape(b, t, 2, 4, 96).transpose(-1, -2).flatten(2)
        x = self.project(flattened).transpose(1, 2)
        x = x + self.time1(x)
        x = x + self.time2(x)
        if self.uniform_attention:
            temporal = x.new_full((b, t), 1./t)
        else:
            temporal = ((self.temporal_key(x.transpose(1, 2))*query[:, -1:, :]).sum(-1)/(32.**.5)).softmax(-1)
        pooled = (x*temporal[:, None]).sum(-1)
        self.last_spatial_attention = spatial.detach()
        self.last_temporal_attention = temporal.detach()
        return self.readout(torch.cat((pooled, x[:, :, -1]), -1))


class AlignmentTrajectory(OvernightTrajectory):
    def __init__(self, cfg, recipe='R', no_rgb=False):
        if recipe not in RECIPES:
            raise ValueError(recipe)
        super().__init__(cfg, recipe='recovery', no_rgb=no_rgb)
        self.recipe = recipe
        if 'A' in recipe:
            self.visual = AlignedVision(self.visual)
        self.last_prediction = None

    def encoder(self, x, first_history_indices=None, scene_rgb=None, scene_feature=None,
                ped_attribute=None, scene_attribute=None, attribute_mask=None, **kwargs):
        if first_history_indices is not None or scene_feature is not None:
            raise ValueError('Only full observed histories and raw pixels are accepted.')
        motion, _ = self.encode_variable_length_seqs(x)
        if self.no_rgb:
            vision = x.new_zeros(len(x), 128)
        else:
            if scene_rgb is None:
                raise ValueError('Missing raw RGB.')
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                vision = self.visual(scene_rgb, x) if 'A' in self.recipe else self.visual(scene_rgb)
            vision = vision.float()
        attributes = self.attributes_encoder(ped_attribute, scene_attribute, attribute_mask)
        if attributes is None:
            attributes = x.new_zeros(len(x), 256)
        else:
            attributes = self.attribute_norm(attributes)
            if attribute_mask is not None:
                attributes = attributes * attribute_mask.any(-1, keepdim=True)
        self.observed_visual = vision
        self.observed_context = torch.cat((vision, attributes), -1)
        last = motion[:, -1]
        return last + self.fusion(torch.cat((last, vision, attributes), -1))

    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        self.last_prediction = output[1]
        return output

    def auxiliary_loss(self, observed, target):
        if 'L' not in self.recipe:
            return observed.new_zeros(())
        # Supervise the existing complete trajectory, not another decoder/head.
        # Future coordinates are labels only. Apply equally to RGB and NoRGB.
        delta = (self.last_prediction-target[:, :, None])*observed.new_tensor([1., 1080./1920., 1., 1080./1920.])
        center = delta[..., :2].square().mean(-1)
        bbox = center + .25*delta[..., 2:].square().mean(-1)
        winner = bbox.mean(1).argmin(-1).detach()
        rows = torch.arange(len(observed), device=observed.device)
        endpoint = center[:, -1][rows, winner].clamp_min(1e-12).sqrt()
        late = center[:, -15:].mean(1)[rows, winner].clamp_min(1e-12).sqrt()
        return (6.*endpoint+3.*late).mean()
