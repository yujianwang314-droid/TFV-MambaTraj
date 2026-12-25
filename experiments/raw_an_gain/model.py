"""AN follow-up: observed visual dynamics, modest supervision, persistent context.

All constructors initialize from scratch. Copies below are same-constructor
random tensors, never trained checkpoints. All variants share an explicitly
reported normalization of the otherwise unnormalized motion endpoint bypass.
"""
import torch
from torch import nn
from torch.nn import functional as F
from experiments.raw_tsm_alignment.model import AlignmentTrajectory, AlignedVision
from experiments.raw_tsm_e2e.model import RawTemporalVision

RECIPES = ('AN', 'AND', 'ANG', 'ANC', 'ANDG', 'ANDGC')


def stable_diagonal_kl(mu_q, logvar_q, mu_p, logvar_p):
    """Same diagonal Gaussian KL in float64/log-ratio form, without clipping."""
    q, p = logvar_q.double(), logvar_p.double()
    difference = mu_q.double()-mu_p.double()
    terms = torch.exp(q-p) + difference.square()*torch.exp(-p) - 1. + p-q
    result = .5*terms.sum(-1).mean()
    # Keep the original free-bits floor, not a new max clamp or skipped batch.
    return result.clamp_min(.001).to(mu_q.dtype)


class ChangeAlignedVision(AlignedVision):
    def __init__(self, initial):
        # This constructor's random CNN is replaced ONLY by the already fresh
        # AN tensors so existing shared weights have identical initialization.
        super().__init__(RawTemporalVision())
        self.load_state_dict(initial.state_dict(), strict=True)
        self.change = nn.Sequential(nn.Linear(1536, 64), nn.LayerNorm(64),
                                    nn.GELU(), nn.Linear(64, 128))

    def forward(self, pixels, observed):
        b, t, views, c, h, w = pixels.shape
        if (t, views, c) != (15, 2, 3):
            raise ValueError('Expected 15 observed frames, two RGB crops.')
        x = pixels.float().div(127.5).sub(1.)
        x = x.permute(0, 2, 1, 3, 4, 5).reshape(b*views*t, c, h, w)
        x = self.blocks(self.stem(x).unflatten(0, (b*views, t)))
        x = F.avg_pool2d(x.flatten(0, 1), (x.shape[-2]//2, x.shape[-1]//2))
        tokens = x.reshape(b, views, t, 96, 4).permute(0, 2, 1, 4, 3).flatten(2, 3)
        velocity = torch.cat((torch.zeros_like(observed[:, :1]),
                              (observed[:, 1:]-observed[:, :-1])*30.), 1)
        query = self.geometry_query(torch.cat((observed, velocity), -1))
        if self.uniform_attention:
            spatial = tokens.new_full((b, t, 8), 1./8.)
        else:
            keys = self.spatial_key(tokens)+self.spatial_position[None, None]
            spatial = ((keys*query[:, :, None]).sum(-1)/(32.**.5)).softmax(-1)
        weighted = tokens*(spatial[..., None]*8.)
        flattened = weighted.reshape(b, t, 2, 4, 96).transpose(-1, -2).flatten(2)
        temporal_features = self.project(flattened).transpose(1, 2)
        temporal_features = temporal_features+self.time1(temporal_features)
        temporal_features = temporal_features+self.time2(temporal_features)
        if self.uniform_attention:
            temporal = temporal_features.new_full((b, t), 1./t)
        else:
            temporal = ((self.temporal_key(temporal_features.transpose(1, 2))*query[:, -1:, :])
                        .sum(-1)/(32.**.5)).softmax(-1)
        pooled = (temporal_features*temporal[:, None]).sum(-1)
        appearance = self.readout(torch.cat((pooled, temporal_features[:, :, -1]), -1))
        # Differences precede geometry weighting: changing attention weights
        # alone cannot create a difference of identical CNN token values.
        # TSM boundary padding can still affect constant clips; this is NOT
        # optical flow, and independently trained static controls are required.
        delta = tokens[:, 1:]-tokens[:, :-1]
        weights = spatial[:, 1:, :, None]*8.
        signed = (delta*weights).mean(1).flatten(1)
        magnitude = (delta.abs()*weights).mean(1).flatten(1)
        self.last_spatial_attention = spatial.detach()
        self.last_temporal_attention = temporal.detach()
        return appearance+self.change(torch.cat((signed, magnitude), -1))


class ANGainTrajectory(AlignmentTrajectory):
    def __init__(self, cfg, recipe='AN', no_rgb=False):
        if recipe not in RECIPES:
            raise ValueError(recipe)
        super().__init__(cfg, 'AN', no_rgb=no_rgb)
        self.recipe = recipe
        # The main temporal path is normalized, but AN adds a raw endpoint
        # projection afterwards. Isolate that bypass normalization identically
        # for every RGB/NoRGB recipe; no fusion/output clamp, no new parameters.
        motion = self.tf_motion_encoder
        projection = motion.endpoint_projection
        motion.endpoint_projection = nn.Sequential(
            nn.LayerNorm(projection.in_features, elementwise_affine=False), projection)
        if 'D' in recipe:
            self.visual = ChangeAlignedVision(self.visual)
        if 'C' in recipe:
            if self.cfg.DEC_INPUT_SIZE != 256 or self.cfg.DEC_WITH_Z or self.mode_step_conditioning:
                raise ValueError('C preserves the standard 256-wide single BiTraP decoder.')
            # Low rank, one observed context for both directions of the SAME
            # shared decoder; NoRGB retains the identical attribute route.
            self.context_projection = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 64),
                                                    nn.GELU(), nn.Linear(64, 512, bias=False))
        self.goal_aux = (nn.Sequential(nn.Linear(640, 64), nn.GELU(), nn.Linear(64, 6))
                         if 'G' in recipe else None)
        self.aux_weight = .02
        self.observed_motion = None
        self.diagnostics = {}

    def encoder(self, x, first_history_indices=None, scene_rgb=None, scene_feature=None,
                ped_attribute=None, scene_attribute=None, attribute_mask=None, **kwargs):
        if first_history_indices is not None or scene_feature is not None:
            raise ValueError('Only full observed histories and raw image pixels are allowed.')
        motion, _ = self.encode_variable_length_seqs(x)
        if self.no_rgb:
            vision = x.new_zeros(len(x), 128)
        else:
            if scene_rgb is None:
                raise ValueError('Missing observed RGB.')
            with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
                vision = self.visual(scene_rgb, x)
            vision = vision.float()
        attributes = self.attributes_encoder(ped_attribute, scene_attribute, attribute_mask)
        if attributes is None:
            attributes = x.new_zeros(len(x), 256)
        else:
            attributes = self.attribute_norm(attributes)
            if attribute_mask is not None:
                attributes = attributes*attribute_mask.any(-1, keepdim=True)
        self.observed_visual = vision
        self.observed_context = torch.cat((vision, attributes), -1)
        self.observed_motion = motion[:, -1]
        self.diagnostics = {'motion_absmax': self.observed_motion.detach().abs().max(),
                            'visual_absmean': vision.detach().abs().mean()}
        return self.observed_motion+self.fusion(torch.cat((self.observed_motion, vision, attributes), -1))

    def auxiliary_loss(self, observed, target):
        if self.goal_aux is None:
            return observed.new_zeros(())
        # Same head/loss exists for RGB AND NoRGB. Stop-gradient context avoids
        # making the shared motion backbone worse to force visual dependence.
        inputs = torch.cat((self.observed_visual, self.observed_motion.detach(),
                            self.observed_context[:, 128:].detach()), -1)
        horizons = observed.new_tensor([15., 30., 45.])
        velocity = (observed[:, -1, :2]-observed[:, -5, :2])/4.
        linear = observed[:, -1:, :2]+velocity[:, None]*horizons[None, :, None]
        desired = ((target[:, [14, 29, 44], :2]-linear)*observed.new_tensor([19.2, 10.8])).flatten(1)
        loss = self.aux_weight*F.smooth_l1_loss(self.goal_aux(inputs), desired.detach())
        self.diagnostics['auxiliary_weighted'] = loss.detach()
        self.diagnostics['aux_target_absmean_100px'] = desired.detach().abs().mean()
        return loss

    def gaussian_latent_net(self, enc_h, cur_state, target=None, z_mode=None,
                            head=None, num_samples=None):
        # This study fixes learned_modes/K20; there is no sampling-policy search.
        if head is not None or self.cfg.LATENT_SAMPLING != 'learned_modes':
            raise ValueError('Only the fixed single-head learned-modes protocol is supported.')
        count = self.K if num_samples is None else int(num_samples)
        if count != 20:
            raise ValueError('K must remain 20.')
        prior = self.p_z_x(enc_h)
        mu_p, lv_p = prior.split(self.cfg.LATENT_DIM, -1)
        if target is not None:
            initial = self.node_future_encoder_h(cur_state)
            initial = torch.stack((initial, torch.zeros_like(initial)), 0)
            _, hidden = self.gt_goal_encoder(target, initial)
            hidden = hidden.permute(1, 0, 2).flatten(1)
            hidden = F.dropout(hidden, p=.25, training=self.training)
            posterior = self.q_z_xy(torch.cat((enc_h, hidden), -1))
            mu, lv = posterior.split(self.cfg.LATENT_DIM, -1)
            kl = stable_diagonal_kl(mu, lv, mu_p, lv_p)
        else:
            mu, lv, kl = mu_p, lv_p, 0.0
        self.diagnostics['prior_logvar_absmax'] = lv_p.detach().abs().max()
        self.diagnostics['sampled_logvar_absmax'] = lv.detach().abs().max()
        anchors = self.latent_mode_offsets-self.latent_mode_offsets.mean(0, keepdim=True)
        anchors = anchors/anchors.square().mean().sqrt().clamp_min(1e-6)
        samples = anchors[None].expand(len(enc_h), -1, -1)
        if target is not None:
            samples = samples+float(getattr(self.cfg, 'LATENT_MODE_NOISE', .25))*torch.randn_like(samples)
        std = torch.exp(.5*lv)
        z = mu[:, None]+float(getattr(self.cfg, 'LATENT_SCALE', 1.))*samples*std[:, None]
        if z_mode:
            z = torch.cat((mu[:, None], z), 1)
        # Deliberately no nan_to_num, prediction clipping or skipped samples.
        return z, kl
