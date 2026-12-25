"""Frozen RGB encoders and motion-conditioned visual fusion for JAAD.

The first RGB experiment used one frame and added a pooled scene vector after
the motion sequence had already been compressed.  That makes it impossible to
tell whether a visual cue belongs to the early or late observed motion.  The
temporal fusion module below keeps a short ordered set of global and
pedestrian-centred tokens and lets every motion token query that set.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torchvision.models import (ResNet18_Weights, resnet18,
                                MobileNet_V3_Small_Weights, mobilenet_v3_small)
from torchvision.ops import roi_align
from .tf_bimamba import _MambaBlock


class FrozenSceneEncoder(nn.Module):
    """ImageNet ResNet-18 features: global scene plus pedestrian ROI context."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        # Frozen BatchNorm statistics must remain ImageNet statistics.
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, images: Tensor, boxes: Tensor) -> tuple[Tensor, Tensor]:
        x = (images - self.mean.to(images)) / self.std.to(images)
        net = self.backbone
        x = net.conv1(x)
        x = net.bn1(x)
        x = net.relu(x)
        x = net.maxpool(x)
        x = net.layer1(x)
        x = net.layer2(x)
        local_map = net.layer3(x)  # [B, 256, 14, 14] for 224px images
        global_map = net.layer4(local_map)
        global_feature = net.avgpool(global_map).flatten(1)  # [B, 512]

        # input bbox is normalized cx, cy, w, h. RoIAlign uses local-map pixels.
        centers, sizes = boxes[..., :2].clamp(0, 1), boxes[..., 2:].clamp_min(1e-4)
        x1y1 = (centers - 0.5 * sizes).clamp(0, 1)
        x2y2 = (centers + 0.5 * sizes).clamp(0, 1)
        feature_size = local_map.shape[-1]
        indices = torch.arange(images.shape[0], device=images.device, dtype=boxes.dtype).unsqueeze(1)
        rois = torch.cat((indices, x1y1 * feature_size, x2y2 * feature_size), dim=1)
        roi_feature = roi_align(local_map, rois, output_size=(3, 3), spatial_scale=1.0,
                                sampling_ratio=2, aligned=True).mean(dim=(2, 3))
        return global_feature, roi_feature


class FrozenMobileNetSceneEncoder(nn.Module):
    """Frozen ImageNet MobileNetV3-Small, with global and pedestrian ROI features.

    Use the last stride-16 map (48x14x14 at 224px) for ROIAlign, matching
    ResNet18 layer3's spatial resolution. Global features use the final
    576x7x7 map. Native channels are retained for the existing input projections.
    """

    def __init__(self):
        super().__init__()
        self.backbone = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1).features
        self.backbone.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, images, boxes):
        x = (images - self.mean.to(images)) / self.std.to(images)
        local_map = None
        for index, layer in enumerate(self.backbone):
            x = layer(x)
            if index == 8:
                local_map = x
        global_feature = x.mean(dim=(2, 3))
        centers, sizes = boxes[..., :2].clamp(0, 1), boxes[..., 2:].clamp_min(1e-4)
        x1y1 = (centers - 0.5 * sizes).clamp(0, 1)
        x2y2 = (centers + 0.5 * sizes).clamp(0, 1)
        feature_size = local_map.shape[-1]
        indices = torch.arange(images.shape[0], device=images.device,
                               dtype=boxes.dtype).unsqueeze(1)
        rois = torch.cat((indices, x1y1 * feature_size, x2y2 * feature_size), dim=1)
        roi_feature = roi_align(local_map, rois, output_size=(3, 3), spatial_scale=1.0,
                                sampling_ratio=2, aligned=True).mean(dim=(2, 3))
        return global_feature, roi_feature


class FrozenMobileNetCropSceneEncoder(FrozenMobileNetSceneEncoder):
    """Shared MobileNet weights for full scenes and high-resolution crops.

    roi_images must be cropped from source-resolution observed frames. Never
    silently substitute crops of the already downsampled scene thumbnail.
    """

    @torch.no_grad()
    def encode_roi(self, roi_images):
        normalized = (roi_images - self.mean.to(roi_images)) / self.std.to(roi_images)
        return self.backbone(normalized).mean(dim=(2, 3))

    @torch.no_grad()
    def forward(self, images, boxes=None, roi_images=None):
        if roi_images is None:
            raise ValueError('Source-resolution pedestrian crops are required; '
                             'use tools/cache_jaad_pedestrian_crops.py.')
        return self.encode_roi(images), self.encode_roi(roi_images)


def make_frozen_scene_encoder(backbone='resnet18'):
    if backbone == 'resnet18':
        return FrozenSceneEncoder()
    if backbone == 'mobilenet_v3_small':
        return FrozenMobileNetSceneEncoder()
    if backbone == 'mobilenet_v3_small_crop':
        return FrozenMobileNetCropSceneEncoder()
    raise ValueError(f'Unsupported frozen RGB backbone: {backbone}')


class TrainableSceneEncoder(nn.Module):
    """ResNet-18 scene encoder for genuine end-to-end training.

    ``pretrained=False`` is intentionally the default.  In the scratch
    experiment every visual parameter is initialized with the new model and
    receives trajectory-loss gradients; no V2 weight or cached RGB feature is
    used.  The optional ImageNet branch is retained only for future ablations.
    """

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, images: Tensor, boxes: Tensor) -> tuple[Tensor, Tensor]:
        """Encode flattened [B*T,3,H,W] frames and matched normalized boxes."""
        x = (images - self.mean.to(images)) / self.std.to(images)
        net = self.backbone
        x = net.conv1(x)
        x = net.bn1(x)
        x = net.relu(x)
        x = net.maxpool(x)
        x = net.layer1(x)
        x = net.layer2(x)
        local_map = net.layer3(x)
        global_map = net.layer4(local_map)
        global_feature = net.avgpool(global_map).flatten(1)

        centers, sizes = boxes[..., :2].clamp(0, 1), boxes[..., 2:].clamp_min(1e-4)
        x1y1 = (centers - 0.5 * sizes).clamp(0, 1)
        x2y2 = (centers + 0.5 * sizes).clamp(0, 1)
        feature_size = local_map.shape[-1]
        indices = torch.arange(images.shape[0], device=images.device, dtype=boxes.dtype).unsqueeze(1)
        rois = torch.cat((indices, x1y1 * feature_size, x2y2 * feature_size), dim=1)
        roi_feature = roi_align(local_map, rois, output_size=(3, 3), spatial_scale=1.0,
                                sampling_ratio=2, aligned=True).mean(dim=(2, 3))
        return global_feature, roi_feature


class SceneConditionedFusion(nn.Module):
    """Inject frozen global/ROI RGB evidence as a gated residual into motion."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.encoder = FrozenSceneEncoder()
        self.scene_projection = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.gate = nn.Linear(2 * hidden_size, hidden_size)
        # Preserve the motion-only checkpoint at the start of fine-tuning.
        # A tiny residual lets every RGB adapter layer receive a gradient while
        # avoiding a random scene feature that overwhelms motion dynamics.
        nn.init.normal_(self.scene_projection[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.scene_projection[-1].bias)
        nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, motion_feature: Tensor, images: Tensor | None = None,
                last_boxes: Tensor | None = None, cached_feature: Tensor | None = None) -> Tensor:
        if cached_feature is None:
            if images is None or last_boxes is None:
                raise ValueError('Scene fusion requires RGB images/boxes or a cached scene feature.')
            global_feature, roi_feature = self.encoder(images, last_boxes)
            cached_feature = torch.cat((global_feature, roi_feature), dim=-1)
        scene_feature = self.scene_projection(cached_feature)
        gate = torch.sigmoid(self.gate(torch.cat((motion_feature, scene_feature), dim=-1)))
        return motion_feature + gate * scene_feature


class TemporalSceneCrossFusion(nn.Module):
    """Fuse ordered global/ROI visual tokens with the motion-token sequence.

    The ResNet remains frozen because JAAD is too small to safely fine-tune an
    ImageNet backbone.  All adaptation is in this lightweight module.  Global
    and ROI descriptors are deliberately kept as distinct token types: road
    layout and pedestrian appearance/nearby context answer different questions.
    A small residual adapter is used so a V2 motion checkpoint is an almost
    exact starting point rather than being overwritten by random RGB features.
    """

    def __init__(self, hidden_size: int, temporal_steps: int = 5,
                 attention_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_size % attention_heads:
            raise ValueError('hidden_size must be divisible by attention_heads')
        self.temporal_steps = int(temporal_steps)
        if self.temporal_steps < 2:
            raise ValueError('Temporal scene fusion requires at least two frames.')

        self.encoder = FrozenSceneEncoder()
        self.global_projection = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.roi_projection = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Depth-wise temporal filters start as identities.  They can learn
        # appearance/context changes without discarding the current-frame cue.
        self.global_temporal = nn.Conv1d(hidden_size, hidden_size, 3, padding=1,
                                         groups=hidden_size, bias=False)
        self.roi_temporal = nn.Conv1d(hidden_size, hidden_size, 3, padding=1,
                                      groups=hidden_size, bias=False)
        self._init_identity_temporal_filter(self.global_temporal)
        self._init_identity_temporal_filter(self.roi_temporal)
        self.global_delta = nn.Linear(hidden_size, hidden_size, bias=False)
        self.roi_delta = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.zeros_(self.global_delta.weight)
        nn.init.zeros_(self.roi_delta.weight)

        self.visual_time_embedding = nn.Parameter(
            torch.zeros(1, self.temporal_steps, hidden_size)
        )
        self.motion_time_embedding = nn.Parameter(
            torch.zeros(1, 15, hidden_size)
        )
        self.visual_type_embedding = nn.Parameter(torch.zeros(2, hidden_size))
        nn.init.normal_(self.visual_time_embedding, std=1e-3)
        nn.init.normal_(self.motion_time_embedding, std=1e-3)
        nn.init.normal_(self.visual_type_embedding, std=1e-3)
        self.cross_attention = nn.MultiheadAttention(
            hidden_size, attention_heads, dropout=dropout, batch_first=True
        )
        self.residual_adapter = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Small but non-zero: all visual layers receive gradients from the
        # first update while V2's motion representation remains dominant.
        nn.init.normal_(self.residual_adapter[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.residual_adapter[-1].bias)
        self.gate = nn.Linear(2 * hidden_size, hidden_size)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -4.0)

    @staticmethod
    def _init_identity_temporal_filter(layer: nn.Conv1d) -> None:
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[:, 0, 1] = 1.0

    @staticmethod
    def _temporal_delta(tokens: Tensor) -> Tensor:
        delta = torch.zeros_like(tokens)
        delta[:, 1:] = tokens[:, 1:] - tokens[:, :-1]
        return delta

    def _encode_from_images(self, images: Tensor, boxes: Tensor) -> Tensor:
        if images.ndim != 5 or boxes.ndim != 3:
            raise ValueError('Temporal RGB inputs must be [B,S,3,H,W] and [B,S,4].')
        batch, steps = images.shape[:2]
        if steps != self.temporal_steps:
            raise ValueError(f'Expected {self.temporal_steps} RGB frames, got {steps}.')
        # The dataset stores all observed boxes but only a short evenly-spaced
        # subset of RGB frames.  Select the matching boxes when features are
        # computed online instead of from the cache.
        if boxes.shape[1] != steps:
            indices = torch.linspace(0, boxes.shape[1] - 1, steps,
                                     device=boxes.device).round().long()
            boxes = boxes[:, indices]
        global_feature, roi_feature = self.encoder(
            images.flatten(0, 1), boxes.flatten(0, 1)
        )
        return torch.cat((global_feature, roi_feature), dim=-1).view(batch, steps, 768)

    def _visual_tokens(self, features: Tensor) -> Tensor:
        if features.ndim != 3 or features.shape[-1] != 768:
            raise ValueError('Temporal scene cache must have shape [B,S,768].')
        if features.shape[1] != self.temporal_steps:
            raise ValueError(
                f'Expected {self.temporal_steps} cached frames, got {features.shape[1]}. '
                'Rebuild the RGB feature cache for this configuration.'
            )
        global_tokens = self.global_projection(features[..., :512])
        roi_tokens = self.roi_projection(features[..., 512:])
        global_tokens = self.global_temporal(global_tokens.transpose(1, 2)).transpose(1, 2)
        roi_tokens = self.roi_temporal(roi_tokens.transpose(1, 2)).transpose(1, 2)
        global_tokens = global_tokens + self.global_delta(self._temporal_delta(global_tokens))
        roi_tokens = roi_tokens + self.roi_delta(self._temporal_delta(roi_tokens))
        time = self.visual_time_embedding[:, :features.shape[1]]
        global_tokens = global_tokens + time + self.visual_type_embedding[0]
        roi_tokens = roi_tokens + time + self.visual_type_embedding[1]
        # [global(t0..), ROI(t0..)] preserves temporal order within each type.
        return torch.cat((global_tokens, roi_tokens), dim=1)

    def forward(self, motion_tokens: Tensor, images: Tensor | None = None,
                boxes: Tensor | None = None,
                cached_feature: Tensor | None = None) -> Tensor:
        if cached_feature is None:
            if images is None or boxes is None:
                raise ValueError('Temporal scene fusion requires RGB frames/boxes or cached features.')
            cached_feature = self._encode_from_images(images, boxes)
        visual_tokens = self._visual_tokens(cached_feature)
        if motion_tokens.shape[1] > self.motion_time_embedding.shape[1]:
            raise ValueError('Observed motion sequence exceeds configured positional embeddings.')
        query = motion_tokens + self.motion_time_embedding[:, :motion_tokens.shape[1]]
        attended, _ = self.cross_attention(query, visual_tokens, visual_tokens, need_weights=False)
        residual = self.residual_adapter(attended)
        gate = torch.sigmoid(self.gate(torch.cat((motion_tokens, residual), dim=-1)))
        return motion_tokens + gate * residual


class CachedTemporalSceneMambaFusion(nn.Module):
    """Fast, stable RGB fusion for training the trajectory model from scratch.

    CNN descriptors are computed once and stored as ``[N,S,Cglobal+Croi]``. This
    module therefore trains only the temporal/fusion layers, but it does not
    load any trajectory-model checkpoint.  Five evenly-spaced observations
    retain the beginning, middle and current scene while avoiding the heavy
    redundancy of running a CNN over all 15 neighbouring video frames.

    Motion tokens first query separate global and pedestrian-ROI tokens.  A
    forward Mamba then models how that visual context evolves over the full
    15-step motion timeline.  The last projection and gate are deliberately
    conservative: at initialization RGB is a small residual instead of a
    random replacement for the motion representation.
    """

    def __init__(self, hidden_size: int, temporal_steps: int = 5,
                 attention_heads: int = 4, d_state: int = 32, expand: int = 1,
                 dropout: float = 0.0, residual_limit: float = 0.0,
                 modality_dropout: float = 0.0,
                 inference_scale: float = 1.0, global_dim: int = 512,
                 roi_dim: int = 256, token_calibration: bool = False,
                 residual_bound: str = 'elementwise_tanh',
                 center_reference_path: str = '', reference_mode: str = 'center',
                 force_reference: bool = False, temporal_mamba: bool = True) -> None:
        super().__init__()
        if residual_limit < 0 or not 0 <= modality_dropout < 1:
            raise ValueError('Invalid visual residual limit or modality dropout.')
        self.residual_limit = float(residual_limit)
        self.modality_dropout = float(modality_dropout)
        self.inference_scale = float(inference_scale)
        if self.inference_scale < 0:
            raise ValueError('Visual inference scale must be non-negative.')
        if hidden_size % attention_heads:
            raise ValueError('hidden_size must be divisible by attention_heads')
        self.temporal_steps = int(temporal_steps)
        self.global_dim, self.roi_dim = int(global_dim), int(roi_dim)
        self.token_calibration = bool(token_calibration)
        if residual_bound not in {'elementwise_tanh', 'smooth_rms'}:
            raise ValueError(f'Unknown visual residual bound: {residual_bound}')
        self.residual_bound = residual_bound
        if reference_mode not in {'center', 'impute'}:
            raise ValueError(f'Unknown scene reference mode: {reference_mode}')
        if not center_reference_path and (reference_mode == 'impute' or force_reference):
            raise ValueError('Reference imputation/control requires a training-mean descriptor.')
        self.reference_mode = reference_mode
        self.force_reference = bool(force_reference)
        reference = None
        if center_reference_path:
            reference = torch.from_numpy(np.array(
                np.load(center_reference_path, allow_pickle=False), dtype=np.float32, copy=True))
            expected = (self.temporal_steps, self.global_dim + self.roi_dim)
            if tuple(reference.shape) != expected or not torch.isfinite(reference).all():
                raise ValueError(f'Visual centering reference must be finite with shape {expected}.')
            if dropout != 0:
                raise ValueError('Centered visual responses require deterministic attention (dropout=0).')
            reference = reference.unsqueeze(0)
        # Persistent data-derived buffer: saved in the checkpoint, not a learned
        # parameter. None adds no state key, preserving old checkpoint loading.
        self.register_buffer('reference_feature', reference)
        if self.temporal_steps < 2:
            raise ValueError('Cached temporal Mamba fusion requires at least two frames.')

        self.global_projection = nn.Sequential(
            nn.LayerNorm(self.global_dim), nn.Linear(self.global_dim, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.roi_projection = nn.Sequential(
            nn.LayerNorm(self.roi_dim), nn.Linear(self.roi_dim, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.visual_time_embedding = nn.Parameter(
            torch.zeros(1, self.temporal_steps, hidden_size)
        )
        self.motion_time_embedding = nn.Parameter(torch.zeros(1, 15, hidden_size))
        self.visual_type_embedding = nn.Parameter(torch.zeros(2, hidden_size))
        nn.init.normal_(self.visual_time_embedding, std=1e-3)
        nn.init.normal_(self.motion_time_embedding, std=1e-3)
        nn.init.normal_(self.visual_type_embedding, std=1e-3)

        self.motion_norm = nn.LayerNorm(hidden_size)
        self.cross_attention = nn.MultiheadAttention(
            hidden_size, attention_heads, dropout=dropout, batch_first=True
        )
        self.attention_norm = nn.LayerNorm(hidden_size)
        self.temporal_mamba = (_MambaBlock(hidden_size, d_state, expand)
                               if temporal_mamba else None)
        self.temporal_norm = nn.LayerNorm(hidden_size)
        self.residual_adapter = nn.Sequential(
            nn.Linear(hidden_size, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Roughly 1% RMS perturbation after the initial sigmoid gate.  This is
        # large enough for gradients to reach attention/Mamba immediately but
        # far below the 50% uncalibrated injection used by the old E2E branch.
        nn.init.normal_(self.residual_adapter[-1].weight, mean=0.0, std=5e-3)
        nn.init.zeros_(self.residual_adapter[-1].bias)
        self.gate = nn.Linear(2 * hidden_size, hidden_size)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def _visual_tokens(self, features: Tensor) -> Tensor:
        feature_dim = self.global_dim + self.roi_dim
        if features.ndim != 3 or features.shape[-1] != feature_dim:
            raise ValueError(f'Temporal scene cache must have shape [B,S,{feature_dim}].')
        if features.shape[1] != self.temporal_steps:
            raise ValueError(
                f'Expected {self.temporal_steps} cached frames, got {features.shape[1]}.'
            )
        time = self.visual_time_embedding
        global_tokens = self.global_projection(features[..., :self.global_dim])
        roi_tokens = self.roi_projection(features[..., self.global_dim:])
        if self.token_calibration:
            # Native MobileNet global/ROI channel capacities differ sharply.
            # Balance their token scales without adding trainable parameters.
            global_tokens = nn.functional.layer_norm(global_tokens, (global_tokens.shape[-1],))
            roi_tokens = nn.functional.layer_norm(roi_tokens, (roi_tokens.shape[-1],))
        global_tokens = global_tokens + time + self.visual_type_embedding[0]
        roi_tokens = roi_tokens + time + self.visual_type_embedding[1]
        return torch.cat((global_tokens, roi_tokens), dim=1)

    def _visual_context(self, query: Tensor, features: Tensor) -> Tensor:
        visual_tokens = self._visual_tokens(features)
        attended, _ = self.cross_attention(
            query, visual_tokens, visual_tokens, need_weights=False
        )
        attended = self.attention_norm(attended)
        return self._temporal_context(attended)

    def _temporal_context(self, attended: Tensor) -> Tensor:
        if self.token_calibration:
            # Keep the selective recurrence input and its residual contribution
            # on comparable scales. The original path remains bit-for-bit
            # unchanged when this opt-in visual-only calibration is disabled.
            attended = nn.functional.layer_norm(attended, (attended.shape[-1],))
            if self.temporal_mamba is None:
                # Ablate only the recurrent contribution; retain attention,
                # positional encodings and the existing output normalization.
                return self.temporal_norm(attended)
            temporal = self.temporal_mamba(attended)
            temporal = nn.functional.layer_norm(temporal, (temporal.shape[-1],))
            visual_sequence = self.temporal_norm(attended + temporal)
        else:
            visual_sequence = self.temporal_norm(
                attended if self.temporal_mamba is None
                else attended + self.temporal_mamba(attended))
        return visual_sequence

    def visual_auxiliary_features(self, features: Tensor) -> Tensor:
        """RGB-only training supervision: no motion query or future inputs.

        Reuses the same global/ROI projections, attention and temporal Mamba
        that the deployed visual path uses. An auxiliary gradient reaches visual
        features without passing through a closed gate or saturated limiter.
        No second visual Mamba is created.
        """
        tokens = self._visual_tokens(features)
        global_tokens, roi_tokens = tokens.split(self.temporal_steps, dim=1)
        query = nn.functional.layer_norm(.5*(global_tokens+roi_tokens), (tokens.shape[-1],))
        return self._visual_context(query, features)[:, -1]

    def forward(self, motion_tokens: Tensor, images: Tensor | None = None,
                boxes: Tensor | None = None,
                cached_feature: Tensor | None = None,
                return_context: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        if cached_feature is None:
            raise ValueError(
                'cached_temporal_mamba requires precomputed global/ROI features.'
            )
        if motion_tokens.shape[1] > self.motion_time_embedding.shape[1]:
            raise ValueError('Observed motion sequence exceeds configured positional embeddings.')
        if self.reference_mode == 'impute':
            reference = self.reference_feature.expand(len(motion_tokens), -1, -1)
            # Reference dropout is an INPUT substitution, not a zeroed OUTPUT.
            # Keep the same one RNG draw even for the always-reference control.
            keep = (torch.rand(len(motion_tokens), 1, 1, device=motion_tokens.device)
                    >= self.modality_dropout) if self.training and self.modality_dropout > 0 else None
            if self.force_reference:
                cached_feature = reference
            elif keep is not None:
                cached_feature = torch.where(keep, cached_feature, reference)
        motion = self.motion_norm(motion_tokens)
        query = motion + self.motion_time_embedding[:, :motion_tokens.shape[1]]
        visual_sequence = self._visual_context(query, cached_feature)
        residual = self.residual_adapter(visual_sequence)
        if self.reference_feature is not None and self.reference_mode == 'center':
            reference_sequence = self._visual_context(
                query, self.reference_feature.expand(len(motion_tokens), -1, -1))
            # Share weights AND motion queries; do not detach the reference.
            # Image-independent adapter biases cancel. Mean-image input gives
            # exactly zero update, so it cannot serve as a hidden motion MLP.
            residual = residual - self.residual_adapter(reference_sequence)
            visual_sequence = visual_sequence - reference_sequence
        gate = torch.sigmoid(self.gate(torch.cat((motion, residual), dim=-1)))
        update = gate * residual
        if self.residual_limit > 0:
            # Bound the *final* update relative to motion RMS. Small initial
            # weights alone did not prevent >60% visual drift after training.
            scale = motion_tokens.detach().square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            limit = self.residual_limit * scale
            if self.residual_bound == 'smooth_rms':
                # Bound update RMS, not every channel independently. The old
                # tanh turned open channels into a fixed +/-limit pattern and
                # closed gates suppressed the rest. A joint smooth norm keeps
                # directional image differences differentiable at large norms.
                update = update / torch.sqrt(
                    1.0 + (update / limit).square().mean(-1, keepdim=True))
            else:
                update = limit * torch.tanh(update / limit)
        if self.training and self.modality_dropout > 0 and self.reference_mode != 'impute':
            # Drop entire visual histories, not individual timesteps. No
            # inverted-dropout rescaling: the residual bound stays valid.
            keep = torch.rand(len(update), 1, 1, device=update.device) >= self.modality_dropout
            update = update * keep.to(update.dtype)
        elif not self.training:
            update = update * self.inference_scale
        # Do not normalize after fusion: a post-fusion LayerNorm changes the
        # proven motion-only representation even when the RGB residual is zero.
        fused = motion_tokens + update
        # ``visual_sequence`` is deliberately exposed only as an optional
        # context. It is the output of motion-query cross-attention followed
        # by temporal Mamba (minus the reference context if centered), before
        # the conservative residual bottleneck. A
        # trajectory model can therefore use visual evidence at its final
        # state without having to enlarge the token-level residual enough to
        # destabilise the motion encoder.
        return (fused, visual_sequence) if return_context else fused


class EndToEndTemporalSceneMambaFusion(nn.Module):
    """15-frame RGB fusion: spatial encoder -> cross-attention -> Mamba.

    Unlike the cached/frozen branch, this class receives every observed frame
    online.  The trajectory loss therefore propagates through the fusion,
    attention, temporal Mamba, ROIAlign and all ResNet layers.
    """

    def __init__(self, hidden_size: int, temporal_steps: int = 15,
                 attention_heads: int = 4, d_state: int = 64, expand: int = 2,
                 pretrained_backbone: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        if hidden_size % attention_heads:
            raise ValueError('hidden_size must be divisible by attention_heads')
        self.temporal_steps = int(temporal_steps)
        if self.temporal_steps != 15:
            raise ValueError('End-to-end JAAD visual fusion is defined for all 15 observed frames.')
        self.encoder = TrainableSceneEncoder(pretrained=pretrained_backbone)
        self.global_projection = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.roi_projection = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, hidden_size), nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.visual_time_embedding = nn.Parameter(torch.zeros(1, temporal_steps, hidden_size))
        self.motion_time_embedding = nn.Parameter(torch.zeros(1, temporal_steps, hidden_size))
        self.visual_type_embedding = nn.Parameter(torch.zeros(2, hidden_size))
        nn.init.normal_(self.visual_time_embedding, std=0.02)
        nn.init.normal_(self.motion_time_embedding, std=0.02)
        nn.init.normal_(self.visual_type_embedding, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            hidden_size, attention_heads, dropout=dropout, batch_first=True
        )
        # Attention produces one visual context token per motion timestep.
        # A causal, forward Mamba then models the 15-frame evolution without
        # re-reading future observed-frame context in the visual branch.
        self.temporal_mamba = _MambaBlock(hidden_size, d_state, expand)
        self.visual_norm = nn.LayerNorm(hidden_size)
        self.gate = nn.Linear(2 * hidden_size, hidden_size)
        self.output_norm = nn.LayerNorm(hidden_size)

    def _visual_tokens(self, images: Tensor, boxes: Tensor) -> Tensor:
        if images.ndim != 5 or boxes.ndim != 3:
            raise ValueError('Expected all RGB frames [B,15,3,H,W] and boxes [B,15,4].')
        batch, steps = images.shape[:2]
        if steps != self.temporal_steps or boxes.shape[1] != self.temporal_steps:
            raise ValueError('End-to-end scene fusion requires exactly 15 aligned observed frames.')
        global_feature, roi_feature = self.encoder(images.flatten(0, 1), boxes.flatten(0, 1))
        global_tokens = self.global_projection(global_feature).view(batch, steps, -1)
        roi_tokens = self.roi_projection(roi_feature).view(batch, steps, -1)
        global_tokens = global_tokens + self.visual_time_embedding + self.visual_type_embedding[0]
        roi_tokens = roi_tokens + self.visual_time_embedding + self.visual_type_embedding[1]
        return torch.cat((global_tokens, roi_tokens), dim=1)

    def forward(self, motion_tokens: Tensor, images: Tensor | None = None,
                boxes: Tensor | None = None, cached_feature: Tensor | None = None) -> Tensor:
        if cached_feature is not None:
            raise ValueError('End-to-end temporal Mamba fusion must not use cached RGB features.')
        if images is None or boxes is None:
            raise ValueError('End-to-end temporal Mamba fusion requires RGB frames and boxes.')
        if motion_tokens.shape[1] != self.temporal_steps:
            raise ValueError('Motion and visual histories must have the same 15-frame length.')
        visual_tokens = self._visual_tokens(images, boxes)
        query = motion_tokens + self.motion_time_embedding
        attended, _ = self.cross_attention(query, visual_tokens, visual_tokens, need_weights=False)
        visual_sequence = self.visual_norm(self.temporal_mamba(attended) + attended)
        gate = torch.sigmoid(self.gate(torch.cat((motion_tokens, visual_sequence), dim=-1)))
        return self.output_norm(motion_tokens + gate * visual_sequence)


__all__ = ['SceneConditionedFusion', 'TemporalSceneCrossFusion',
           'CachedTemporalSceneMambaFusion', 'EndToEndTemporalSceneMambaFusion']
