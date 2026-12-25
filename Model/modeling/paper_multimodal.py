"""Paper-style visual, attribute and reliability-aware fusion encoders.

Only observed RGB frames and observed behavior annotations are consumed.
The trajectory decoder remains the existing BiTraP decoder.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .tf_bimamba import _MambaBlock


class PaperVisualEncoder(nn.Module):
    def __init__(self, dimension=512, d_state=64, expand=2, pretrained=True,
                 dropout=0.1):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights).features
        self.project = nn.Sequential(nn.Conv2d(576, dimension, 1),
                                     nn.GroupNorm(16, dimension), nn.GELU())
        self.spatial_score = nn.Sequential(nn.Linear(dimension, dimension),
                                           nn.GELU(), nn.Linear(dimension, 1))
        self.temporal_mamba = _MambaBlock(dimension, d_state, expand)
        self.norm = nn.LayerNorm(dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(self, images):
        if images is None or images.ndim != 5:
            raise ValueError('Expected observed RGB [B,T,3,H,W].')
        batch, steps = images.shape[:2]
        pixels = images.flatten(0, 1)
        # The dataset stores [0,1] RGB; use ImageNet normalization for pretrained weights.
        mean = pixels.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = pixels.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        fmap = self.project(self.backbone((pixels - mean) / std))
        tokens = fmap.flatten(2).transpose(1, 2)
        weights = self.spatial_score(tokens).softmax(dim=1)
        visual = (tokens * weights).sum(dim=1).reshape(batch, steps, -1)
        return self.norm(visual + self.dropout(self.temporal_mamba(visual)))


class PaperAttributeEncoder(nn.Module):
    def __init__(self, dimension=512, behavior_dim=4):
        super().__init__()
        self.ped = nn.Sequential(nn.Linear(4, dimension // 2), nn.GELU(),
                                 nn.Linear(dimension // 2, dimension // 2))
        self.behavior = nn.LSTM(behavior_dim, dimension // 2, batch_first=True)
        self.project = nn.Sequential(nn.Linear(dimension, dimension), nn.GELU(),
                                     nn.Linear(dimension, dimension))

    def forward(self, ped_attribute, behavior_sequence, attribute_mask):
        if ped_attribute is None or behavior_sequence is None:
            raise ValueError('Paper attribute encoder requires static and observed behavior inputs.')
        batch, steps = behavior_sequence.shape[:2]
        ped_mask = attribute_mask[:, :1] if attribute_mask is not None else ped_attribute.new_ones(batch, 1)
        static = self.ped(torch.cat((ped_attribute, ped_mask), dim=-1)) * ped_mask
        dynamic, _ = self.behavior(behavior_sequence)
        return self.project(torch.cat((static[:, None].expand(-1, steps, -1), dynamic), dim=-1))


class ReliabilityAwareFusion(nn.Module):
    def __init__(self, dimension=512):
        super().__init__()
        self.reliability = nn.ModuleList([
            nn.Sequential(nn.Linear(dimension, dimension // 4), nn.GELU(),
                          nn.Linear(dimension // 4, 1)) for _ in range(3)])
        self.relevance = nn.ModuleList([
            nn.Sequential(nn.Linear(dimension, dimension // 4), nn.GELU(),
                          nn.Linear(dimension // 4, 1)) for _ in range(3)])
        self.norm = nn.LayerNorm(dimension)

    def forward(self, motion, visual, attributes, modality_mask=None,
                return_details=False):
        if motion.shape != visual.shape or motion.shape != attributes.shape:
            raise ValueError('All modalities must be [B,T,d] with identical shapes.')
        modalities = (motion, visual, attributes)
        scores, reliabilities, relevances = [], [], []
        for index, features in enumerate(modalities):
            pooled = features.mean(dim=1)
            reliability = self.reliability[index](pooled).sigmoid()
            relevance = self.relevance[index](pooled)
            reliabilities.append(reliability)
            relevances.append(relevance)
            scores.append(relevance + (reliability + 1e-6).log())
        logits = torch.cat(scores, dim=-1)
        if modality_mask is not None:
            if modality_mask.shape != logits.shape or not modality_mask.any(dim=-1).all():
                raise ValueError('Require a [B,3] mask with at least one valid modality.')
            logits = logits.masked_fill(~modality_mask.bool(), -torch.inf)
        weights = torch.softmax(logits, dim=-1)
        fused = sum(weights[:, index, None, None] * features
                    for index, features in enumerate(modalities))
        output = self.norm(fused)
        # Diagnostics are not supervision or calibrated reliability estimates.
        self.last_details = {
            'r': torch.cat(reliabilities, dim=-1).detach(),
            's': torch.cat(relevances, dim=-1).detach(),
            'weights': weights.detach()}
        return (output, self.last_details) if return_details else output


class SingleScoreFusion(nn.Module):
    """One joint scoring MLP, not separate reliability/relevance estimators."""

    def __init__(self, dimension=512):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(3 * dimension, dimension // 4),
                                   nn.GELU(), nn.Linear(dimension // 4, 3))
        self.norm = nn.LayerNorm(dimension)

    def forward(self, motion, visual, attributes, modality_mask=None,
                return_details=False):
        if motion.shape != visual.shape or motion.shape != attributes.shape:
            raise ValueError('All modalities must be [B,T,d] with identical shapes.')
        modalities = (motion, visual, attributes)
        pooled = torch.stack([features.mean(dim=1) for features in modalities], dim=1)
        if modality_mask is not None:
            if (modality_mask.shape != pooled.shape[:2]
                    or not modality_mask.any(dim=-1).all()):
                raise ValueError('Require a [B,3] mask with at least one valid modality.')
            # A missing modality must not affect the OTHER modalities' logits
            # through the joint scoring network (including training dropout).
            pooled = pooled * modality_mask.to(pooled.dtype).unsqueeze(-1)
        raw_logits = self.score(pooled.flatten(1))
        logits = (raw_logits if modality_mask is None else
                  raw_logits.masked_fill(~modality_mask.bool(), -torch.inf))
        weights = logits.softmax(dim=-1)
        fused = sum(weights[:, index, None, None] * features
                    for index, features in enumerate(modalities))
        output = self.norm(fused)
        self.last_details = {'logits': raw_logits.detach(), 'weights': weights.detach()}
        return (output, self.last_details) if return_details else output


class MotionResidualReliabilityFusion(nn.Module):
    """Paper r/s weights over aligned features; preserve the motion identity.

    This is a documented revision of Eq.16, NOT the unchanged original formula.
    No reliability target, forced visual weight or anti-shuffle loss is added.
    """

    def __init__(self, dimension=256, residual_init=.10, residual_max=.30,
                 rms_limit=.25, weighting='adaptive', detach_context_motion=False,
                 residual_form='context_sum'):
        super().__init__()
        if not 0 < residual_init < residual_max or rms_limit <= 0:
            raise ValueError('Invalid residual initialization or RMS limit.')
        if weighting not in {'adaptive', 'uniform'}:
            raise ValueError('Unknown multimodal weighting strategy.')
        self.weighting = weighting
        self.detach_context_motion = bool(detach_context_motion)
        if residual_form not in {'context_sum', 'candidate_mix'}:
            raise ValueError('Unknown motion-residual fusion form.')
        self.residual_form = residual_form
        self.residual_max, self.rms_limit = float(residual_max), float(rms_limit)
        self.alignment = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, dimension))
            for _ in range(3)])
        for alignment in self.alignment:
            nn.init.eye_(alignment[1].weight)
            nn.init.zeros_(alignment[1].bias)
        if weighting == 'adaptive':
            # Score construction must not change common correction weights or
            # the data-order RNG relative to the head-free uniform control.
            with torch.random.fork_rng(devices=[]):
                self.reliability = nn.ModuleList([
                    nn.Sequential(nn.Linear(dimension, dimension//4), nn.GELU(),
                                  nn.Linear(dimension//4, 1)) for _ in range(3)])
                self.relevance = nn.ModuleList([
                    nn.Sequential(nn.Linear(dimension, dimension//4), nn.GELU(),
                                  nn.Linear(dimension//4, 1)) for _ in range(3)])
                # Neutral initial logits; no weight floor or modality prior.
                for head in list(self.reliability) + list(self.relevance):
                    nn.init.normal_(head[-1].weight, std=1e-3)
                    nn.init.zeros_(head[-1].bias)
        self.context_norm = nn.LayerNorm(dimension)
        self.correction = nn.Sequential(nn.Linear(2*dimension, dimension),
                                        nn.LayerNorm(dimension), nn.GELU(),
                                        nn.Linear(dimension, dimension))
        nn.init.normal_(self.correction[-1].weight, std=5e-3)
        nn.init.zeros_(self.correction[-1].bias)
        self.residual_logit = nn.Parameter(torch.tensor(math.log(
            residual_init/(residual_max-residual_init))))

    def forward(self, motion, visual, attributes, modality_mask=None,
                return_details=False):
        if motion.shape != visual.shape or motion.shape != attributes.shape:
            raise ValueError('All modalities must be [B,T,d] with identical shapes.')
        if modality_mask is None:
            modality_mask = torch.ones(len(motion), 3, device=motion.device, dtype=torch.bool)
        if modality_mask.shape != (len(motion), 3) or not modality_mask[:, 0].all():
            raise ValueError('Residual fusion requires a valid motion anchor for every sample.')
        # Optional training-gradient isolation: preserve all forward values,
        # while the motion anchor is optimized only through its identity path.
        # The alignment/scoring parameters themselves remain trainable.
        context_motion = motion.detach() if self.detach_context_motion else motion
        aligned = [layer(features) for layer, features in
                   zip(self.alignment, (context_motion, visual, attributes))]
        pooled = [features.mean(1) for features in aligned]
        details = {}
        if self.weighting == 'adaptive':
            r = torch.cat([head(value).sigmoid() for head, value in
                           zip(self.reliability, pooled)], -1)
            s = torch.cat([head(value) for head, value in zip(self.relevance, pooled)], -1)
            logits = s + (r+1e-6).log()
            weights = logits.masked_fill(~modality_mask.bool(), -torch.inf).softmax(-1)
            details.update(r=r.detach(), s=s.detach())
        else:
            weights = modality_mask.to(motion.dtype)
            weights = weights/weights.sum(-1, keepdim=True)
        if self.residual_form == 'context_sum':
            # Original path retained, including operation order.
            context = self.context_norm(sum(weights[:, i, None, None]*features
                                            for i, features in enumerate(aligned)))
            query = F.layer_norm(context_motion, (motion.shape[-1],))
            gain = self.residual_max*self.residual_logit.sigmoid()
            update = gain*self.correction(torch.cat((query, context), -1))
            limit = self.rms_limit*motion.detach().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            update = update/torch.sqrt(1+(update/limit).square().mean(-1, keepdim=True))
        else:
            # One SHARED feature-correction MLP, evaluated on two contexts.
            # These are feature candidates, not trajectory decoders or models.
            context = self.context_norm(torch.stack(aligned[1:], dim=1))
            query = F.layer_norm(context_motion, (motion.shape[-1],))[:, None]
            query = query.expand(-1, 2, -1, -1)
            gain = self.residual_max*self.residual_logit.sigmoid()
            corrections = gain*self.correction(torch.cat((query, context), -1))
            limit = self.rms_limit*motion.detach().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            corrections = corrections/torch.sqrt(1+
                (corrections/limit[:, None]).square().mean(-1, keepdim=True))
            weighted = weights[:, 1:, None, None]*corrections
            update = weighted.sum(1)
            details.update(candidate_update_RMS=corrections.square().mean((2, 3)).sqrt().detach(),
                           weighted_candidate_update_RMS=weighted.square().mean((2, 3)).sqrt().detach())
        output = motion+update
        details.update(weights=weights.detach(), residual_gain=gain.detach(),
                       update_to_motion_RMS=(update.square().mean(-1).sqrt()/
                           motion.square().mean(-1).sqrt().clamp_min(1e-6)).detach(),
                       aligned_branch_RMS=torch.stack([
                           value.square().mean((1, 2)).sqrt() for value in aligned], -1).detach())
        self.last_details = details
        return (output, details) if return_details else output


__all__ = ['PaperVisualEncoder', 'PaperAttributeEncoder', 'ReliabilityAwareFusion',
           'SingleScoreFusion', 'MotionResidualReliabilityFusion']
