"""Scratch RGB experiments. No checkpoint loading, calibrated gates or clamps.

R: preserve the motion endpoint's amplitude; unbounded multimodal residual.
D: R + explicit signed/absolute temporal changes + a training-only visual task.
C: D + persistent observed context in the ONE shared bidirectional decoder.
"""
import torch
from torch import nn
from torch.nn import functional as F
from experiments.raw_tsm_e2e.model import RawTemporalVision, RawTSMTrajectory


class DynamicVision(RawTemporalVision):
    def __init__(self):
        super().__init__()
        self.change = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 128))

    def forward(self, pixels):
        b, t, views, c, h, w = pixels.shape
        assert t == 15 and views == 2 and c == 3
        x = pixels.float().div(127.5).sub(1.0)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(b*views*t, c, h, w)
        x = self.blocks(self.stem(x).unflatten(0, (b*views, t)))
        x = F.avg_pool2d(x.flatten(0, 1), (x.shape[-2]//2, x.shape[-1]//2))
        x = x.reshape(b, views, t, -1).permute(0, 2, 1, 3).flatten(2)
        x = self.project(x).transpose(1, 2)
        x = x + self.time1(x)
        x = x + self.time2(x)
        appearance = self.readout(torch.cat((x.mean(-1), x[:, :, -1]), -1))
        # Signed displacement and change magnitude retain information lost by
        # temporal mean pooling; all frames lie inside the observation window.
        change = torch.cat((x[:, :, -1]-x[:, :, 0],
                            (x[:, :, 1:]-x[:, :, :-1]).abs().mean(-1)), -1)
        return appearance + self.change(change)


class OvernightTrajectory(RawTSMTrajectory):
    def __init__(self, cfg, recipe='recovery', no_rgb=False):
        super().__init__(cfg, visual_bfloat16=True, no_rgb=no_rgb)
        if recipe not in ('recovery', 'dynamics', 'context'):
            raise ValueError(recipe)
        self.recipe = recipe
        self.motion_norm = nn.Identity()
        # No tanh, zero-init switch, calibration, capped residual or eval scale.
        # The direct motion path preserves the encoder's endpoint magnitude.
        self.fusion = nn.Sequential(nn.Linear(640, 256), nn.GELU(), nn.Linear(256, 256))
        if recipe in ('dynamics', 'context'):
            self.visual = DynamicVision()
            self.visual_supervision = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 6))
        else:
            self.visual_supervision = None
        self.context_projection = nn.Linear(384, 512) if recipe == 'context' else None

    def encoder(self, x, first_history_indices=None, scene_rgb=None, scene_feature=None,
                ped_attribute=None, scene_attribute=None, attribute_mask=None, **kwargs):
        if first_history_indices is not None or scene_feature is not None:
            raise ValueError('Only full observed histories and raw RGB pixels are supported.')
        motion, _ = self.encode_variable_length_seqs(x)
        if self.no_rgb:
            vision = x.new_zeros(len(x), 128)
        else:
            if scene_rgb is None:
                raise ValueError('Missing observed pixels.')
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                vision = self.visual(scene_rgb)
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

    def auxiliary_loss(self, observed, target):
        if self.visual_supervision is None or self.no_rgb:
            return observed.new_zeros(())
        # Future coordinates are loss targets ONLY, never encoder/decoder inputs.
        # Predict departures from observed constant velocity at .5, 1, 1.5 sec.
        horizons = observed.new_tensor([15., 30., 45.])
        velocity = (observed[:, -1, :2]-observed[:, -5, :2])/4.
        linear = observed[:, -1:, :2] + velocity[:, None]*horizons[None, :, None]
        scale = observed.new_tensor([1920., 1080.])/100.
        desired = ((target[:, [14, 29, 44], :2]-linear)*scale).flatten(1)
        return .05*F.smooth_l1_loss(self.visual_supervision(self.observed_visual), desired)

    def pred_future_traj(self, dec_h, G, head=None):
        if self.context_projection is None:
            return super().pred_future_traj(dec_h, G, head)
        if head is not None or self.cfg.DEC_WITH_Z or self.mode_step_conditioning:
            raise ValueError('This isolated experiment uses one standard shared decoder.')
        b, k = G.shape[:2]
        if self.mode_conditioning and self.mode_direct_decoder_bias:
            if dec_h.ndim == 2:
                dec_h = dec_h[:, None].expand(-1, k, -1)
            dec_h = dec_h + self.mode_embeddings[:k][None]
        context = self.context_projection(self.observed_context)
        cf, cb = [v[:, None].expand(-1, k, -1).reshape(b*k, -1)
                  for v in context.chunk(2, -1)]
        hf = self.enc_h_to_forward_h(dec_h).reshape(b*k, -1)
        sequence = []
        for _ in range(self.cfg.PRED_LEN):
            hf = self.traj_dec_forward(self.traj_dec_input_forward(hf)+cf, hf)
            sequence.append(hf)
        hb = self.enc_h_to_back_h(dec_h).reshape(b*k, -1)
        xb = self.traj_dec_input_backward(G).reshape(b*k, -1)
        outputs = []
        for t in range(self.cfg.PRED_LEN-1, -1, -1):
            hb = self.traj_dec_backward(xb+cb, hb)
            y = self.traj_output(torch.cat((hb, sequence[t]), -1))
            xb = self.traj_dec_input_backward(y)
            outputs.append(y.reshape(b, k, 4))
        return torch.stack(outputs[::-1], 1)
