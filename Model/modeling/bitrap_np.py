'''
Defined classes:
    class BiTraPNP()
Some utilities are cited from Trajectron++
'''
import sys
import numpy as np
import copy
from collections import defaultdict
import torch
from torch import nn, optim
from torch.nn import functional as F
import torch.nn.utils.rnn as rnn

from .latent_net import CategoricalLatent, kl_q_p
from .gmm2d import GMM2D
from .gmm4d import GMM4D
from .dynamics.integrator import SingleIntegrator
from .tf_bimamba import TimeFrequencyBiMambaHistoryEncoder
from .scene_encoder import (SceneConditionedFusion, TemporalSceneCrossFusion,
                            CachedTemporalSceneMambaFusion,
                            EndToEndTemporalSceneMambaFusion)
from .attributes_encoder import AttributesEncoder
from Model.utils.scene_features import scene_feature_channels
from .paper_multimodal import (PaperVisualEncoder, PaperAttributeEncoder,
                               ReliabilityAwareFusion, SingleScoreFusion,
                               MotionResidualReliabilityFusion)
from Model.layers.loss import cvae_loss, mutual_inf_mc, bbox_metric_surrogate

class BiTraPNP(nn.Module):
    def __init__(self, cfg, dataset_name=None):
        super(BiTraPNP, self).__init__()
        self.cfg = copy.deepcopy(cfg)
        self.K = self.cfg.K 
        self.param_scheduler = None
        self.register_buffer('_latent_codebook', self._make_latent_codebook(),
                             persistent=False)
        if getattr(self.cfg, 'LATENT_SAMPLING', 'random') == 'learned_modes':
            self.latent_mode_offsets = nn.Parameter(self._latent_codebook.clone())
        else:
            self.register_parameter('latent_mode_offsets', None)
        # ``tf_bimamba`` replaces only the observed-history GRU.  The future
        # posterior GRU and bidirectional decoder below are intentionally kept:
        # they implement BiTraP's conditional generative decoder.
        self.motion_encoder_type = getattr(self.cfg, 'MOTION_ENCODER', 'gru')
        self.paper_multimodal = getattr(self.cfg, 'SCENE_FUSION', '') == 'paper_reliability'
        self.parallel_multimodal = getattr(self.cfg, 'MULTIMODAL_FUSION', 'residual') in {
            'paper_softmax', 'single_score_softmax', 'motion_residual_softmax',
            'late_ptinet_add', 'late_gmu', 'late_film'}
        self.encoder_feature_dim = int(getattr(self.cfg, 'PAPER_ENCODER_DIM',
                                               self.cfg.ENC_HIDDEN_SIZE)) if self.paper_multimodal else self.cfg.ENC_HIDDEN_SIZE
        if self.motion_encoder_type == 'gru':
            self.box_embed = nn.Sequential(nn.Linear(self.cfg.GLOBAL_INPUT_DIM, self.cfg.INPUT_EMBED_SIZE),
                                            nn.ReLU())
            self.box_encoder = nn.GRU(input_size=self.cfg.INPUT_EMBED_SIZE,
                                      hidden_size=self.cfg.ENC_HIDDEN_SIZE,
                                      batch_first=True)
            self.tf_motion_encoder = None
        elif self.motion_encoder_type in {'tf_bimamba', 'tf_bimamba_v1'}:
            if self.cfg.GLOBAL_INPUT_DIM != 4:
                raise ValueError('tf_bimamba expects cx, cy, w, h inputs (GLOBAL_INPUT_DIM=4).')
            self.box_embed = self.box_encoder = None
            self.tf_motion_encoder = TimeFrequencyBiMambaHistoryEncoder(
                hidden_size=self.encoder_feature_dim,
                input_normalization=getattr(self.cfg, 'MOTION_INPUT_NORMALIZATION', 'zero-one'),
                d_state=getattr(self.cfg, 'MOTION_MAMBA_D_STATE', 64),
                expand=getattr(self.cfg, 'MOTION_MAMBA_EXPAND', 2),
                spectral_hidden_dim=getattr(self.cfg, 'MOTION_SPECTRAL_HIDDEN_DIM', 64),
                attention_heads=getattr(self.cfg, 'MOTION_ATTENTION_HEADS', 4),
                dropout=self.cfg.DROPOUT,
                legacy_implementation=self.motion_encoder_type == 'tf_bimamba_v1',
                frequency_fusion=getattr(self.cfg, 'MOTION_FREQUENCY_FUSION', 'scalar_zero'),
                spectral_ablation=getattr(self.cfg, 'MOTION_SPECTRAL_ABLATION', 'full'),
                temporal_backbone=getattr(self.cfg, 'MOTION_TEMPORAL_BACKBONE', 'bi_mamba'),
                temporal_hidden_size=getattr(self.cfg, 'MOTION_TEMPORAL_HIDDEN_SIZE', None),
                temporal_mamba_d_state=getattr(self.cfg, 'MOTION_TEMPORAL_MAMBA_D_STATE', None),
                temporal_mamba_expand=getattr(self.cfg, 'MOTION_TEMPORAL_MAMBA_EXPAND', None),
                temporal_transformer_ffn=getattr(self.cfg, 'MOTION_TEMPORAL_TRANSFORMER_FFN', 1024),
                temporal_transformer_layers=getattr(self.cfg, 'MOTION_TEMPORAL_TRANSFORMER_LAYERS', 1),
                temporal_mamba_backend=getattr(self.cfg, 'MOTION_MAMBA_BACKEND', 'default'),
                nd_mamba_source=getattr(self.cfg, 'MOTION_ND_MAMBA_SOURCE', ''),
                temporal_mamba_chunk_size=getattr(self.cfg, 'MOTION_MAMBA_CHUNK_SIZE', 15),
            )
        else:
            raise ValueError(f'Unknown MOTION_ENCODER: {self.motion_encoder_type}')
        self.scene_fusion_mode = getattr(self.cfg, 'SCENE_FUSION', 'legacy_residual')
        self.independent_visual = self.scene_fusion_mode == 'independent_temporal_mamba'
        if self.paper_multimodal:
            if not getattr(self.cfg, 'WITH_RGB', False) or not getattr(self.cfg, 'WITH_ATTRIBUTES', False):
                raise ValueError('Paper reliability fusion requires RGB and attributes.')
            self.scene_fusion = PaperVisualEncoder(
                self.encoder_feature_dim,
                d_state=getattr(self.cfg, 'VISION_MAMBA_D_STATE', 64),
                expand=getattr(self.cfg, 'VISION_MAMBA_EXPAND', 2),
                pretrained=getattr(self.cfg, 'RGB_BACKBONE_PRETRAINED', True),
                dropout=getattr(self.cfg, 'VISION_DROPOUT', 0.1))
            self.attributes_encoder = PaperAttributeEncoder(self.encoder_feature_dim)
            self.reliability_fusion = ReliabilityAwareFusion(self.encoder_feature_dim)
            self.encoder_to_decoder = nn.Linear(self.encoder_feature_dim, self.cfg.ENC_HIDDEN_SIZE)
        elif getattr(self.cfg, 'WITH_RGB', False):
            if self.independent_visual:
                if self.parallel_multimodal or self.cfg.SCENE_CONTEXT_FUSION or self.cfg.RGB_TAIL_START:
                    raise ValueError('Independent visual encoding uses direct fusion, not a legacy fusion/tail adapter.')
                from .independent_visual_mamba import IndependentVisualMambaFusion
                self.scene_fusion = IndependentVisualMambaFusion(
                    dimension=self.cfg.ENC_HIDDEN_SIZE, visual_dimension=self.cfg.INDEPENDENT_VISUAL_DIM,
                    temporal_steps=self.cfg.RGB_TEMPORAL_STEPS,
                    global_dim=scene_feature_channels(self.cfg.RGB_BACKBONE)[0],
                    roi_dim=scene_feature_channels(self.cfg.RGB_BACKBONE)[1],
                    d_state=self.cfg.VISION_MAMBA_D_STATE, expand=self.cfg.VISION_MAMBA_EXPAND,
                    modality_dropout=self.cfg.SCENE_MODALITY_DROPOUT,
                    reference_path=self.cfg.SCENE_CENTER_REFERENCE_PATH, force_reference=self.cfg.SCENE_FORCE_REFERENCE)
            elif self.scene_fusion_mode == 'joint_rgb_convmamba':
                if (self.parallel_multimodal or self.cfg.RGB_BACKBONE != 'joint_convmamba'
                        or self.cfg.RAW_RGB_ENCODER != 'none' or self.cfg.RGB_BACKBONE_PRETRAINED
                        or self.cfg.SCENE_SPATIAL_ADAPTER != 'none'
                        or self.cfg.SCENE_TEMPORAL_MAMBA or self.cfg.SCENE_CONTEXT_FUSION):
                    raise ValueError('Joint RGB scan is scratch, serial-residual and has no extra visual Mamba.')
                from .joint_rgb_convmamba import JointRGBConvMambaFusion
                self.scene_fusion = JointRGBConvMambaFusion(
                    self.cfg.ENC_HIDDEN_SIZE, self.cfg.JOINT_RGB_CNN_CHUNK,
                    self.cfg.JOINT_RGB_SCAN_CHUNK, self.cfg.SCENE_RESIDUAL_LIMIT,
                    self.cfg.SCENE_MODALITY_DROPOUT, self.cfg.SCENE_INFERENCE_SCALE)
            elif self.scene_fusion_mode == 'temporal_cross_attention':
                self.scene_fusion = TemporalSceneCrossFusion(
                    self.cfg.ENC_HIDDEN_SIZE,
                    temporal_steps=getattr(self.cfg, 'RGB_TEMPORAL_STEPS', 5),
                    attention_heads=getattr(self.cfg, 'MOTION_ATTENTION_HEADS', 4),
                    dropout=self.cfg.DROPOUT,
                )
            elif self.scene_fusion_mode == 'cached_temporal_mamba':
                self.scene_fusion = CachedTemporalSceneMambaFusion(
                    self.cfg.ENC_HIDDEN_SIZE,
                    temporal_steps=getattr(self.cfg, 'RGB_TEMPORAL_STEPS', 5),
                    attention_heads=getattr(self.cfg, 'MOTION_ATTENTION_HEADS', 4),
                    d_state=getattr(self.cfg, 'VISION_MAMBA_D_STATE', 32),
                    expand=getattr(self.cfg, 'VISION_MAMBA_EXPAND', 1),
                    dropout=self.cfg.DROPOUT,
                    residual_limit=getattr(self.cfg, 'SCENE_RESIDUAL_LIMIT', 0.0),
                    modality_dropout=getattr(self.cfg, 'SCENE_MODALITY_DROPOUT', 0.0),
                    inference_scale=getattr(self.cfg, 'SCENE_INFERENCE_SCALE', 1.0),
                    global_dim=scene_feature_channels(getattr(self.cfg, 'RGB_BACKBONE', 'resnet18'))[0],
                    roi_dim=scene_feature_channels(getattr(self.cfg, 'RGB_BACKBONE', 'resnet18'))[1],
                    token_calibration=getattr(self.cfg, 'SCENE_TOKEN_CALIBRATION', False),
                    residual_bound=getattr(self.cfg, 'SCENE_RESIDUAL_BOUND', 'elementwise_tanh'),
                    center_reference_path=getattr(self.cfg, 'SCENE_CENTER_REFERENCE_PATH', ''),
                    reference_mode=getattr(self.cfg, 'SCENE_REFERENCE_MODE', 'center'),
                    force_reference=getattr(self.cfg, 'SCENE_FORCE_REFERENCE', False),
                    temporal_mamba=getattr(self.cfg, 'SCENE_TEMPORAL_MAMBA', True),
                )
            elif self.scene_fusion_mode == 'end_to_end_temporal_mamba':
                self.scene_fusion = EndToEndTemporalSceneMambaFusion(
                    self.cfg.ENC_HIDDEN_SIZE,
                    temporal_steps=getattr(self.cfg, 'RGB_TEMPORAL_STEPS', 15),
                    attention_heads=getattr(self.cfg, 'MOTION_ATTENTION_HEADS', 4),
                    d_state=getattr(self.cfg, 'VISION_MAMBA_D_STATE', 64),
                    expand=getattr(self.cfg, 'VISION_MAMBA_EXPAND', 2),
                    pretrained_backbone=getattr(self.cfg, 'RGB_BACKBONE_PRETRAINED', False),
                    dropout=self.cfg.DROPOUT,
                )
            elif self.scene_fusion_mode == 'legacy_residual':
                self.scene_fusion = SceneConditionedFusion(self.cfg.ENC_HIDDEN_SIZE)
            else:
                raise ValueError(f'Unknown SCENE_FUSION: {self.scene_fusion_mode}')
        else:
            self.scene_fusion = None
        self.with_attributes = bool(getattr(self.cfg, 'WITH_ATTRIBUTES', False))
        if not self.paper_multimodal:
            self.attributes_encoder = AttributesEncoder(self.cfg.ENC_HIDDEN_SIZE) if self.with_attributes else None
        self.attribute_fusion = nn.Sequential(
            nn.Linear(self.cfg.ENC_HIDDEN_SIZE * 2, self.cfg.ENC_HIDDEN_SIZE),
            nn.LayerNorm(self.cfg.ENC_HIDDEN_SIZE), nn.ReLU()
        ) if self.with_attributes and not self.paper_multimodal and not self.parallel_multimodal and not self.independent_visual else None
        #encoder for future trajectory
        # self.gt_goal_encoder = nn.Sequential(nn.Linear(self.cfg.DEC_OUTPUT_DIM, 16),
        #                                         nn.ReLU(),
        #                                         nn.Linear(16, 32),
        #                                         nn.ReLU(),
        #                                         nn.Linear(32, self.cfg.GOAL_HIDDEN_SIZE),
        #                                         nn.ReLU())
        self.node_future_encoder_h = nn.Linear(self.cfg.GLOBAL_INPUT_DIM, 32)
        self.gt_goal_encoder = nn.GRU(input_size=self.cfg.DEC_OUTPUT_DIM,
                                        hidden_size=32,
                                        bidirectional=True,
                                        batch_first=True)
        
            
        self.hidden_size = self.cfg.ENC_HIDDEN_SIZE        
        self.p_z_x = nn.Sequential(nn.Linear(self.hidden_size,  
                                            128),
                                    nn.ReLU(),
                                    nn.Linear(128, 64),
                                    nn.ReLU(),
                                    nn.Linear(64, self.cfg.LATENT_DIM*2))
        # posterior
        self.q_z_xy = nn.Sequential(nn.Linear(self.hidden_size + self.cfg.GOAL_HIDDEN_SIZE,
                                            128),
                                    nn.ReLU(),
                                    nn.Linear(128, 64),
                                    nn.ReLU(),
                                    nn.Linear(64, self.cfg.LATENT_DIM*2))

        # goal predictor
        self.goal_decoder = nn.Sequential(nn.Linear(self.hidden_size + self.cfg.LATENT_DIM,
                                                    128),
                                            nn.ReLU(),
                                            nn.Linear(128, 64),
                                            nn.ReLU(),
                                            nn.Linear(64, self.cfg.DEC_OUTPUT_DIM))
        #  add bidirectional predictor
        self.dec_init_hidden_size = self.hidden_size + self.cfg.LATENT_DIM if self.cfg.DEC_WITH_Z else self.hidden_size

        self.enc_h_to_forward_h = nn.Sequential(nn.Linear( self.dec_init_hidden_size, 
                                                      self.cfg.DEC_HIDDEN_SIZE),
                                                nn.ReLU(),
                                                )
        self.traj_dec_input_forward = nn.Sequential(nn.Linear(self.cfg.DEC_HIDDEN_SIZE, 
                                                              self.cfg.DEC_INPUT_SIZE),
                                                    nn.ReLU(),
                                                    )
        self.traj_dec_forward = nn.GRUCell(input_size=self.cfg.DEC_INPUT_SIZE,
                                            hidden_size=self.cfg.DEC_HIDDEN_SIZE) 
        
        self.enc_h_to_back_h = nn.Sequential(nn.Linear( self.dec_init_hidden_size,
                                                      self.cfg.DEC_HIDDEN_SIZE),
                                            nn.ReLU(),
                                            )
        
        self.traj_dec_input_backward = nn.Sequential(nn.Linear(self.cfg.DEC_OUTPUT_DIM, # 2 or 4 
                                                                self.cfg.DEC_INPUT_SIZE),
                                                        nn.ReLU(),
                                                        )
        self.traj_dec_backward = nn.GRUCell(input_size=self.cfg.DEC_INPUT_SIZE,
                                            hidden_size=self.cfg.DEC_HIDDEN_SIZE)

        self.traj_output = nn.Linear(self.cfg.DEC_HIDDEN_SIZE * 2, # merged forward and backward 
                                     self.cfg.DEC_OUTPUT_DIM)
        self.decoder_heads = int(getattr(self.cfg, 'DECODER_HEADS', 1))
        if self.decoder_heads not in {1, 2}:
            raise ValueError('DECODER_HEADS currently supports one or two heads.')
        if self.decoder_heads == 2:
            if self.K % 2:
                raise ValueError('Two decoder heads require an even total K.')
            names = ('node_future_encoder_h', 'gt_goal_encoder', 'p_z_x', 'q_z_xy',
                     'goal_decoder', 'enc_h_to_forward_h', 'traj_dec_input_forward',
                     'traj_dec_forward', 'enc_h_to_back_h', 'traj_dec_input_backward',
                     'traj_dec_backward', 'traj_output')
            self.second_head = nn.ModuleDict({name: copy.deepcopy(getattr(self, name))
                                              for name in names})
        else:
            self.second_head = None
        self.mode_conditioning = bool(getattr(self.cfg, 'MODE_CONDITIONING', False))
        if self.mode_conditioning:
            # One shared decoder remains in use.  These small per-mode
            # conditioning vectors let the K hypotheses specialize without
            # creating a second decoder head or duplicating decoder weights.
            self.mode_embeddings = nn.Parameter(
                0.01 * torch.randn(int(self.cfg.K), self.dec_init_hidden_size))
        # A shared decoder can still give its K candidates distinct, learned
        # contexts.  This adapter conditions the *same* goal MLP and GRU on a
        # mode token; it is deliberately not a per-mode output head or a copy
        # of any decoder weights.  Conditioning the goal as well as the GRU
        # removes the old asymmetry where modes only diversified a trajectory
        # after its endpoint had already been predicted.
        self.mode_condition_goal = bool(
            self.mode_conditioning and getattr(self.cfg, 'MODE_CONDITION_GOAL', False)
        )
        self.mode_direct_decoder_bias = bool(
            self.mode_conditioning and getattr(self.cfg, 'MODE_DIRECT_DECODER_BIAS', True)
        )
        if self.mode_condition_goal:
            self.mode_context_adapter = nn.Linear(
                self.dec_init_hidden_size, self.hidden_size, bias=False)
            nn.init.normal_(self.mode_context_adapter.weight, mean=0.0, std=1e-2)
            self.mode_context_gain = nn.Parameter(torch.tensor(0.10))
        else:
            self.mode_context_adapter = None
            self.register_parameter('mode_context_gain', None)
        self.mode_step_conditioning = bool(
            self.mode_conditioning and getattr(self.cfg, 'MODE_STEP_CONDITIONING', False)
        )
        if self.mode_step_conditioning:
            # One shared recurrent decoder, with a small mode-dependent input
            # bias at every step.  Unlike a second decoder head, these maps
            # neither duplicate GRU parameters nor add an output head.
            self.mode_to_forward_input = nn.Linear(
                self.dec_init_hidden_size, self.cfg.DEC_INPUT_SIZE, bias=False)
            self.mode_to_backward_input = nn.Linear(
                self.dec_init_hidden_size, self.cfg.DEC_INPUT_SIZE, bias=False)
            nn.init.normal_(self.mode_to_forward_input.weight, mean=0.0, std=2e-3)
            nn.init.normal_(self.mode_to_backward_input.weight, mean=0.0, std=2e-3)
        else:
            self.mode_to_forward_input = self.mode_to_backward_input = None
        self.latent_decoder_residual = bool(
            getattr(self.cfg, 'LATENT_DECODER_RESIDUAL', False)
        )
        if self.latent_decoder_residual:
            # A single shared decoder previously received h_x only when
            # DEC_WITH_Z=False: latent samples changed the endpoint but not
            # the recurrent trajectory state.  A bounded residual gives each
            # of the fixed K samples trajectory-level diversity while keeping
            # the decoder architecture and all decoder weights shared.
            self.latent_to_decoder = nn.Sequential(
                nn.Linear(self.cfg.LATENT_DIM, self.hidden_size), nn.Tanh(),
                nn.Linear(self.hidden_size, self.dec_init_hidden_size), nn.Tanh(),
            )
            nn.init.normal_(self.latent_to_decoder[2].weight, mean=0.0, std=2e-3)
            nn.init.zeros_(self.latent_to_decoder[2].bias)
            self.latent_decoder_gain = nn.Parameter(torch.tensor(0.10))
        else:
            self.latent_to_decoder = None
            self.register_parameter('latent_decoder_gain', None)
        # Append experimental RGB-only parameters after all original modules.
        # With a fixed seed this preserves every original encoder/decoder
        # initialization, making a from-scratch visual ablation meaningful.
        self.scene_context_fusion = bool(
            getattr(self.cfg, 'SCENE_CONTEXT_FUSION', False)
            and self.scene_fusion_mode == 'cached_temporal_mamba'
            and getattr(self.cfg, 'WITH_RGB', False)
        )
        if self.scene_context_fusion:
            self.scene_context_adapter = nn.Sequential(
                nn.Linear(self.cfg.ENC_HIDDEN_SIZE * 2, self.cfg.ENC_HIDDEN_SIZE),
                nn.LayerNorm(self.cfg.ENC_HIDDEN_SIZE), nn.GELU(),
                nn.Linear(self.cfg.ENC_HIDDEN_SIZE, self.cfg.ENC_HIDDEN_SIZE),
            )
            self.scene_context_gate = nn.Linear(
                self.cfg.ENC_HIDDEN_SIZE * 2, self.cfg.ENC_HIDDEN_SIZE
            )
            nn.init.normal_(self.scene_context_adapter[-1].weight, mean=0.0, std=2e-3)
            nn.init.zeros_(self.scene_context_adapter[-1].bias)
            nn.init.zeros_(self.scene_context_gate.weight)
            nn.init.constant_(self.scene_context_gate.bias, -2.0)
        else:
            self.scene_context_adapter = self.scene_context_gate = None

        if self.parallel_multimodal:
            if (self.paper_multimodal or self.scene_fusion_mode != 'cached_temporal_mamba'
                    or not self.with_attributes or self.scene_fusion is None
                    or self.scene_context_fusion):
                raise ValueError('Paper softmax experiment requires cached RGB, attributes and no extra scene-context fusion.')
            # These are the old residual FUSION parameters, not visual encoding.
            # Remove rather than count/train unused output adapters and gates.
            del self.scene_fusion.residual_adapter, self.scene_fusion.gate
            if self.cfg.MULTIMODAL_FUSION in ('late_ptinet_add', 'late_gmu', 'late_film'):
                from .alternative_context_fusion import AlternativeContextFusion
                self.reliability_fusion = AlternativeContextFusion(
                    self.cfg.ENC_HIDDEN_SIZE, self.cfg.MULTIMODAL_FUSION,
                    self.cfg.FUSION_RESIDUAL_RMS_LIMIT)
            elif self.cfg.MULTIMODAL_FUSION == 'motion_residual_softmax':
                self.reliability_fusion = MotionResidualReliabilityFusion(
                    self.cfg.ENC_HIDDEN_SIZE,
                    residual_init=self.cfg.FUSION_RESIDUAL_INIT,
                    residual_max=self.cfg.FUSION_RESIDUAL_MAX,
                    rms_limit=self.cfg.FUSION_RESIDUAL_RMS_LIMIT,
                    weighting=self.cfg.FUSION_WEIGHTING,
                    detach_context_motion=self.cfg.FUSION_DETACH_CONTEXT_MOTION,
                    residual_form=self.cfg.FUSION_RESIDUAL_FORM)
            else:
                fusion_class = (SingleScoreFusion if self.cfg.MULTIMODAL_FUSION == 'single_score_softmax'
                                else ReliabilityAwareFusion)
                self.reliability_fusion = fusion_class(self.cfg.ENC_HIDDEN_SIZE)

        self.rgb_tail = None
        if getattr(self.cfg, 'RGB_TAIL_START', 0):
            if (not self.parallel_multimodal or self.scene_fusion_mode != 'cached_temporal_mamba'
                    or self.cfg.RGB_BACKBONE != 'mobilenet_v3_small'):
                raise ValueError('Prefix-tail fine-tuning requires parallel MobileNet cached fusion.')
            from .mobilenet_tail import FineTuneMobileNetTail
            self.rgb_tail = FineTuneMobileNetTail(self.cfg.RGB_TAIL_START)

        self.raw_rgb_encoder = None
        raw_kind = getattr(self.cfg, 'RAW_RGB_ENCODER', 'none')
        if raw_kind != 'none':
            if (self.parallel_multimodal or self.paper_multimodal
                    or self.scene_fusion_mode != 'cached_temporal_mamba'
                    or self.cfg.RGB_BACKBONE != 'raw_recurrent'
                    or self.rgb_tail is not None or not self.cfg.WITH_RGB
                    or self.cfg.SCENE_SPATIAL_ADAPTER != 'none'
                    or self.cfg.RGB_BACKBONE_PRETRAINED):
                raise ValueError('Raw RGB recurrence requires scratch RGB, original serial fusion and no CNN/cache adapter.')
            from .raw_rgb_recurrent import RawRGBRecurrentEncoder
            self.raw_rgb_encoder = RawRGBRecurrentEncoder(raw_kind, self.cfg.RAW_RGB_MICRO_BATCH)
        self.scene_spatial_adapter = None
        spatial_kind = getattr(self.cfg, 'SCENE_SPATIAL_ADAPTER', 'none')
        if spatial_kind != 'none':
            if (self.parallel_multimodal or self.scene_fusion_mode != 'cached_temporal_mamba'
                    or self.cfg.RGB_BACKBONE != 'mobilenet_v3_small' or self.rgb_tail is not None):
                raise ValueError('Spatial visual trial preserves calibrated serial fusion and frozen MobileNet.')
            from .spatial_visual_adapter import SpatialVisualAdapter
            with torch.random.fork_rng(devices=[]):
                self.scene_spatial_adapter = SpatialVisualAdapter(
                    spatial_kind, limit=self.cfg.SCENE_SPATIAL_ADAPTER_LIMIT)

        # Training-only head, appended after all deployed original modules.
        # It never supplies trajectories or future labels to the decoder.
        self.visual_aux_head = None
        self.visual_aux_weight = float(getattr(self.cfg, 'VISUAL_AUX_RESIDUAL_WEIGHT', 0.0))
        if self.visual_aux_weight < 0:
            raise ValueError('Visual auxiliary weight must be nonnegative.')
        if self.visual_aux_weight:
            if (dataset_name != 'JAAD' or self.paper_multimodal or self.parallel_multimodal or self.scene_context_fusion
                    or self.scene_fusion_mode != 'cached_temporal_mamba'
                    or self.cfg.RGB_BACKBONE != 'mobilenet_v3_small'
                    or self.raw_rgb_encoder is not None or self.rgb_tail is not None
                    or self.scene_spatial_adapter is not None or self.scene_fusion is None
                    or self.cfg.GLOBAL_INPUT_DIM != 4 or self.cfg.PRED_LEN != 45
                    or self.cfg.MOTION_INPUT_NORMALIZATION != 'zero-one'
                    or self.cfg.VISUAL_AUX_PIXEL_SCALE <= 0):
                raise ValueError('Visual auxiliary pilot requires the original calibrated JAAD cached MobileNet path.')
            self.visual_aux_head = nn.Sequential(
                nn.LayerNorm(self.cfg.ENC_HIDDEN_SIZE), nn.Linear(self.cfg.ENC_HIDDEN_SIZE, 64),
                nn.GELU(), nn.Linear(64, 6))

    def visual_auxiliary_loss(self, features, observed, target):
        if self.visual_aux_head is None or features is None:
            raise ValueError('Visual supervision needs cached observed RGB features and an enabled training head.')
        if observed.shape[1:] != (15, 4) or target.shape[1:] != (45, 4):
            raise ValueError('Expected observed15 and future45 normalized JAAD boxes.')
        rgb = self.scene_fusion.visual_auxiliary_features(features)
        prediction = self.visual_aux_head(rgb).reshape(-1, 3, 2)
        # Training labels ONLY. Inference never calls this function. Center
        # residuals from constant-velocity extrapolation focus supervision on
        # departures from recent motion rather than absolute image location.
        with torch.no_grad():
            horizons = observed.new_tensor([15., 30., 45.]).view(1, 3, 1)
            velocity = (observed[:, -1, :2]-observed[:, -5, :2])/4
            reference = observed[:, -1:, :2]+horizons*velocity[:, None]
            residual = target[:, [14, 29, 44], :2]-reference
            labels = residual*observed.new_tensor([1920., 1080.])/float(self.cfg.VISUAL_AUX_PIXEL_SCALE)
        return F.smooth_l1_loss(prediction, labels)

    def _make_latent_codebook(self):
        """Deterministic low-discrepancy N(0, I) hypotheses for fixed-K inference.

        Antithetic Sobol points cover the latent volume more uniformly than 10
        independent Gaussian draws and their negatives.  The buffer is not a
        learned parameter and is deliberately absent from checkpoints.
        """
        k, dim = int(self.cfg.K), int(self.cfg.LATENT_DIM)
        if k % 2:
            return torch.empty(0)
        engine = torch.quasirandom.SobolEngine(dim, scramble=False)
        uniform = engine.draw(k // 2 + 1)[1:].clamp_(1e-4, 1.0 - 1e-4)
        half = torch.distributions.Normal(0.0, 1.0).icdf(uniform)
        codebook = torch.cat((half, -half), dim=0)
        return codebook / codebook.square().mean().sqrt().clamp_min(1e-6)

    def gaussian_latent_net(self, enc_h, cur_state, target=None, z_mode=None,
                            head=None, num_samples=None):
        module = (lambda name: getattr(self, name) if head is None else head[name])
        p_z_x, q_z_xy = module('p_z_x'), module('q_z_xy')
        node_future_encoder_h = module('node_future_encoder_h')
        gt_goal_encoder = module('gt_goal_encoder')
        sample_count = self.K if num_samples is None else int(num_samples)
        # get mu, sigma
        # 1. sample z from piror
        z_mu_logvar_p = p_z_x(enc_h)
        z_mu_p = z_mu_logvar_p[:, :self.cfg.LATENT_DIM]
        z_logvar_p = z_mu_logvar_p[:, self.cfg.LATENT_DIM:]
        if target is not None:
            # 2. sample z from posterior, for training only
            initial_h = node_future_encoder_h(cur_state)
            initial_h = torch.stack([initial_h, torch.zeros_like(initial_h, device=initial_h.device)], dim=0)
            _, target_h = gt_goal_encoder(target, initial_h)
            target_h = target_h.permute(1,0,2)
            target_h = target_h.reshape(-1, target_h.shape[1] * target_h.shape[2])
            
            target_h = F.dropout(target_h,
                                p=0.25,
                                training=self.training)

            z_mu_logvar_q = q_z_xy(torch.cat([enc_h, target_h], dim=-1))
            z_mu_q = z_mu_logvar_q[:, :self.cfg.LATENT_DIM]
            z_logvar_q = z_mu_logvar_q[:, self.cfg.LATENT_DIM:]
            Z_mu = z_mu_q
            Z_logvar = z_logvar_q

            # 3. compute KL(q_z_xy||p_z_x)
            KLD = 0.5 * ((z_logvar_q.exp()/z_logvar_p.exp()) + \
                        (z_mu_p - z_mu_q).pow(2)/z_logvar_p.exp() - \
                        1 + \
                        (z_logvar_p - z_logvar_q))
            KLD = KLD.sum(dim=-1).mean()
            KLD = torch.clamp(KLD, min=0.001)
        else:
            Z_mu = z_mu_p
            Z_logvar = z_logvar_p
            KLD = 0.0
        
        # 4. Draw sample
        sampling = getattr(self.cfg, 'LATENT_SAMPLING', 'random')
        if sampling == 'learned_modes':
            anchors = self.latent_mode_offsets - self.latent_mode_offsets.mean(dim=0, keepdim=True)
            anchors = anchors / anchors.square().mean().sqrt().clamp_min(1e-6)
            K_samples = anchors.unsqueeze(0).expand(enc_h.shape[0], -1, -1)
            if target is not None:
                noise = float(getattr(self.cfg, 'LATENT_MODE_NOISE', 0.25))
                K_samples = K_samples + noise * torch.randn_like(K_samples)
        elif sampling == 'sobol_antithetic':
            if sample_count % 2:
                raise ValueError('Sobol antithetic sampling requires an even K.')
            K_samples = self._latent_codebook.to(device=enc_h.device,
                                                  dtype=enc_h.dtype)
            K_samples = K_samples.unsqueeze(0).expand(enc_h.shape[0], -1, -1)
        elif target is None and sampling == 'antithetic':
            if sample_count % 2:
                raise ValueError('Antithetic latent sampling requires an even K.')
            half = torch.randn(enc_h.shape[0], sample_count // 2, self.cfg.LATENT_DIM,
                               device=enc_h.device)
            K_samples = torch.cat((half, -half), dim=1)
        elif sampling in {'random', 'antithetic'}:
            # Training remains iid Gaussian for both modes. Antithetic pairs
            # are an inference-time coverage strategy for the fixed K budget.
            K_samples = torch.randn(enc_h.shape[0], sample_count, self.cfg.LATENT_DIM,
                                    device=enc_h.device)
        else:
            raise ValueError(f'Unknown LATENT_SAMPLING: {sampling}')
        Z_std = torch.exp(0.5 * Z_logvar)
        latent_scale = float(getattr(self.cfg, 'LATENT_SCALE', 1.0))
        Z = Z_mu.unsqueeze(1).repeat(1, sample_count, 1) + latent_scale * K_samples * Z_std.unsqueeze(1).repeat(1, sample_count, 1)

        if z_mode:
            Z = torch.cat((Z_mu.unsqueeze(1), Z), dim=1)
        return Z, KLD 

    def encode_variable_length_seqs(self, original_seqs, lower_indices=None, upper_indices=None, total_length=None):
        '''
        take the input_x, pack it to remove NaN, embed, and run GRU
        '''
        bs, tf = original_seqs.shape[:2]
        if self.tf_motion_encoder is not None:
            # Mamba scans must not cross a sample's valid-history boundary.
            # JAAD uses full fixed-length histories; the loop keeps the generic
            # variable-history API used by the other upstream datasets correct.
            if lower_indices is None:
                return self.tf_motion_encoder(original_seqs), None
            if upper_indices is None:
                upper_indices = torch.full_like(lower_indices, tf - 1)
            if total_length is None:
                total_length = int(upper_indices.max().item()) + 1
            output = original_seqs.new_zeros(bs, total_length, self.encoder_feature_dim)
            for index in range(bs):
                start, end = int(lower_indices[index]), int(upper_indices[index]) + 1
                output[index, start:end] = self.tf_motion_encoder(original_seqs[index:index + 1, start:end])[0]
            return output, None
        if lower_indices is None:
            lower_indices = torch.zeros(bs, dtype=torch.int)
        if upper_indices is None:
            upper_indices = torch.ones(bs, dtype=torch.int) * (tf - 1)
        if total_length is None:
            total_length = max(upper_indices) + 1
        # This is done so that we can just pass in self.prediction_timesteps
        # (which we want to INCLUDE, so this will exclude the next timestep).
        inclusive_break_indices = upper_indices + 1
        pad_list = []
        length_per_batch = []
        for i, seq_len in enumerate(inclusive_break_indices):
            pad_list.append(original_seqs[i, lower_indices[i]:seq_len])
            length_per_batch.append(seq_len-lower_indices[i])
        
        # 1. embed and convert back to pad_list
        x = self.box_embed(torch.cat(pad_list, dim=0))
        pad_list = torch.split(x, length_per_batch)
        
        # 2. run temporal
        packed_seqs = rnn.pack_sequence(pad_list, enforce_sorted=False) 
        packed_output, h_x = self.box_encoder(packed_seqs)
        # pad zeros to the end so that the last non zero value 
        output, _ = rnn.pad_packed_sequence(packed_output,
                                            batch_first=True,
                                            total_length=total_length)
        return output, h_x

    def encoder(self, x, first_history_indices=None, scene_rgb=None, scene_feature=None,
                ped_attribute=None, scene_attribute=None, attribute_mask=None,
                behavior_sequence=None, scene_spatial_feature=None, scene_roi_rgb=None):
        '''
        x: encoder inputs
        '''
        outputs, _ = self.encode_variable_length_seqs(x,
                                                      lower_indices=first_history_indices)
        outputs = F.dropout(outputs,
                            p=self.cfg.DROPOUT,
                            training=self.training)
        if self.independent_visual:
            if scene_feature is None:
                raise ValueError('Independent RGB experiment requires observed cached descriptors.')
            if first_history_indices is not None:
                raise ValueError('Independent JAAD RGB experiment currently requires full observed histories.')
            attributes = (self.attributes_encoder(ped_attribute, scene_attribute, attribute_mask)
                          if self.attributes_encoder is not None else None)
            available = attribute_mask.bool().any(-1) if attribute_mask is not None else None
            return self.scene_fusion(outputs[:, -1], scene_feature, attributes, available,
                                     bypass=getattr(self.cfg, 'SCENE_BYPASS', False))
        if self.paper_multimodal:
            if scene_feature is not None:
                raise ValueError('Paper visual encoder requires observed RGB, not ResNet cache.')
            visual = self.scene_fusion(scene_rgb)
            visual = F.interpolate(visual.transpose(1, 2), size=outputs.shape[1],
                                   mode='linear', align_corners=True).transpose(1, 2)
            attributes = self.attributes_encoder(ped_attribute, behavior_sequence,
                                                 attribute_mask)
            outputs = self.reliability_fusion(outputs, visual, attributes)
            if first_history_indices is not None:
                indices = -(first_history_indices + 1)
                encoded = outputs[torch.arange(outputs.shape[0], device=outputs.device), indices]
            else:
                encoded = outputs[:, -1]
            return self.encoder_to_decoder(encoded)
        if self.parallel_multimodal:
            if scene_feature is None:
                raise ValueError('Paper softmax experiment requires cached global/ROI features.')
            if self.scene_fusion is None:
                visual = torch.zeros_like(outputs)
            else:
                # Preserve the original motion-guided visual attention and
                # temporal Mamba EXACTLY. Only their final aggregation changes.
                visual_encoder = self.scene_fusion
                if self.rgb_tail is not None:
                    if visual_encoder.force_reference:
                        raise ValueError('Pooled-reference controls are not valid for prefix maps.')
                    indices = torch.linspace(0, x.shape[1]-1,
                        visual_encoder.temporal_steps, device=x.device).long()
                    scene_feature = self.rgb_tail(scene_feature, x[:, indices])
                if visual_encoder.force_reference:
                    # Same-capacity training-mean RGB control. Only observed
                    # TRAIN descriptors are stored in this persistent buffer.
                    scene_feature = visual_encoder.reference_feature.expand(len(outputs), -1, -1)
                context_motion = (outputs.detach() if
                    getattr(self.cfg, 'FUSION_DETACH_CONTEXT_MOTION', False) else outputs)
                query = (visual_encoder.motion_norm(context_motion)
                         + visual_encoder.motion_time_embedding[:, :outputs.shape[1]])
                visual = visual_encoder._visual_context(query, scene_feature)
            attributes = self.attributes_encoder(ped_attribute, scene_attribute, attribute_mask)
            if attributes is None:
                attribute_sequence = torch.zeros_like(outputs)
            else:
                attribute_sequence = attributes[:, None].expand(-1, outputs.shape[1], -1)
            available = torch.ones(outputs.shape[0], 3, device=outputs.device, dtype=torch.bool)
            if self.scene_fusion is None or getattr(self.cfg, 'SCENE_BYPASS', False):
                available[:, 1] = False
            if attributes is None:
                available[:, 2] = False
            elif attribute_mask is not None:
                available[:, 2] = attribute_mask.bool().any(dim=-1)
            # Retain p=0.2 training-only visual modality dropout; in softmax
            # fusion a dropped modality is masked and the others renormalized.
            probability = float(getattr(self.cfg, 'SCENE_MODALITY_DROPOUT', 0.0))
            if self.training and probability > 0:
                available[:, 1] &= torch.rand(len(outputs), device=outputs.device) >= probability
            attribute_dropout = float(getattr(self.cfg, 'FUSION_ATTRIBUTE_DROPOUT', 0.0))
            if not 0 <= attribute_dropout < 1:
                raise ValueError('Invalid attribute-modality dropout probability.')
            if self.training and attribute_dropout > 0:
                available[:, 2] &= torch.rand(len(outputs), device=outputs.device) >= attribute_dropout
            outputs = self.reliability_fusion(outputs, visual, attribute_sequence,
                                               modality_mask=available)
            if first_history_indices is not None:
                indices = -(first_history_indices + 1)
                return outputs[torch.arange(len(outputs), device=outputs.device), indices]
            return outputs[:, -1]
        if self.raw_rgb_encoder is not None:
            if scene_feature is not None:
                raise ValueError('Raw RGB experiment must not consume pooled/pretrained image features.')
            scene_feature = self.raw_rgb_encoder(scene_rgb, x)
        if self.scene_spatial_adapter is not None:
            if scene_spatial_feature is None or scene_feature is None:
                raise ValueError('Spatial visual adapter requires aligned observed maps and original pooled descriptors.')
            scene_feature = self.scene_spatial_adapter(scene_feature, scene_spatial_feature, x)
        # Fuse before selecting the final history token.  This preserves the
        # observed temporal alignment between motion and RGB context.
        visual_context = None
        unfused_outputs = outputs
        if self.scene_fusion is not None and self.scene_fusion_mode == 'joint_rgb_convmamba':
            if scene_feature is not None or scene_spatial_feature is not None:
                raise ValueError('Joint RGB scan cannot use pretrained image descriptors/maps.')
            outputs = self.scene_fusion(outputs, images=scene_rgb, roi_images=scene_roi_rgb)
        if self.scene_fusion is not None and self.scene_fusion_mode in {
                'temporal_cross_attention', 'cached_temporal_mamba',
                'end_to_end_temporal_mamba'}:
            if self.scene_context_fusion:
                outputs, visual_context = self.scene_fusion(
                    outputs, images=scene_rgb, boxes=None if scene_rgb is None else x,
                    cached_feature=scene_feature, return_context=True
                )
            else:
                outputs = self.scene_fusion(
                    outputs, images=scene_rgb, boxes=None if scene_rgb is None else x,
                    cached_feature=scene_feature
                )
        if getattr(self.cfg, 'SCENE_BYPASS', False):
            # Matched-initialization no-RGB control. The visual function has
            # been executed above only to match random draws; neither its
            # feature nor any gradient through it reaches the prediction.
            outputs, visual_context = unfused_outputs, None
        if first_history_indices is not None:
            last_index_per_sequence = -(first_history_indices + 1)
            encoded = outputs[torch.arange(first_history_indices.shape[0]), last_index_per_sequence]
        else:
            # if no first_history_indices, all sequences are full length
            encoded = outputs[:, -1, :]
        if visual_context is not None:
            if first_history_indices is not None:
                scene_h = visual_context[torch.arange(first_history_indices.shape[0]),
                                         -(first_history_indices + 1)]
            else:
                scene_h = visual_context[:, -1, :]
            scene_pair = torch.cat([encoded, scene_h], dim=-1)
            scene_update = self.scene_context_adapter(scene_pair)
            scene_gate = torch.sigmoid(self.scene_context_gate(scene_pair))
            encoded = encoded + float(getattr(self.cfg, 'SCENE_CONTEXT_SCALE', 0.20)) * scene_gate * scene_update
        if self.scene_fusion is not None and self.scene_fusion_mode == 'legacy_residual':
            encoded = self.scene_fusion(
                encoded, images=scene_rgb, last_boxes=x[:, -1, :], cached_feature=scene_feature
            )
        if self.attributes_encoder is not None:
            ah = self.attributes_encoder(ped_attribute, scene_attribute, attribute_mask)
            if ah is not None:
                encoded = encoded + float(getattr(self.cfg, 'ATTRIBUTE_RESIDUAL_SCALE', 0.25)) * self.attribute_fusion(
                    torch.cat([encoded, ah], dim=-1))
        return encoded

    def forward(self, input_x, 
                target_y=None, 
                neighbors_st=None, 
                adjacency=None, 
                z_mode=False, 
                cur_pos=None, 
                first_history_indices=None,
                scene_rgb=None,
                scene_feature=None,
                ped_attribute=None, scene_attribute=None, attribute_mask=None,
                behavior_sequence=None, scene_spatial_feature=None, scene_roi_rgb=None):
        '''
        Params:
            input_x: (batch_size, segment_len, dim =2 or 4)
            target_y: (batch_size, pred_len, dim = 2 or 4)
        Returns:
            pred_traj: (batch_size, K, pred_len, 2 or 4)
        '''
        gt_goal = target_y[:, -1] if target_y is not None else None
        cur_pos = input_x[:, -1, :] if cur_pos is None else cur_pos
        batch_size, seg_len, _ = input_x.shape
        # 1. encoder
        h_x = self.encoder(input_x, first_history_indices, scene_rgb=scene_rgb,
                           scene_feature=scene_feature, ped_attribute=ped_attribute,
                           scene_attribute=scene_attribute, attribute_mask=attribute_mask,
                           behavior_sequence=behavior_sequence,
                           scene_spatial_feature=scene_spatial_feature, scene_roi_rgb=scene_roi_rgb)
                   
        cur_pos = input_x[:, None, -1, :] if cur_pos is None else cur_pos.unsqueeze(1)
        heads = [None] if self.decoder_heads == 1 else [None, self.second_head]
        samples_per_head = self.K // len(heads)
        all_goals, all_trajs, head_losses = [], [], []
        for head in heads:
            Z, KLD = self.gaussian_latent_net(
                h_x, input_x[:, -1, :], target_y, z_mode=False,
                head=head, num_samples=samples_per_head)
            if self.mode_condition_goal and head is None:
                mode = self.mode_embeddings[:Z.shape[1]].to(device=Z.device, dtype=Z.dtype)
                mode_context = self.mode_context_adapter(mode)
                mode_context = self.mode_context_gain.tanh() * mode_context
                h_for_modes = h_x.unsqueeze(1) + mode_context.unsqueeze(0)
            else:
                h_for_modes = h_x.unsqueeze(1).expand(-1, Z.shape[1], -1)
            enc_h_and_z = torch.cat([h_for_modes, Z], dim=-1)
            goal_decoder = self.goal_decoder if head is None else head['goal_decoder']
            pred_goal = goal_decoder(enc_h_and_z)
            dec_h = enc_h_and_z if self.cfg.DEC_WITH_Z else h_for_modes
            if self.latent_to_decoder is not None:
                if dec_h.dim() == 2:
                    dec_h = dec_h.unsqueeze(1).expand(-1, Z.shape[1], -1)
                dec_h = dec_h + self.latent_decoder_gain.tanh() * self.latent_to_decoder(Z)
            pred_traj = self.pred_future_traj(dec_h, pred_goal, head=head)
            pred_goal = pred_goal + cur_pos
            pred_traj = pred_traj + cur_pos.unsqueeze(1)
            all_goals.append(pred_goal)
            all_trajs.append(pred_traj)
            if target_y is not None:
                loss_goal, loss_traj = cvae_loss(
                    pred_goal, pred_traj, target_y,
                    best_of_many=self.cfg.BEST_OF_MANY,
                    mode=getattr(self.cfg, 'LOSS_MODE', 'legacy'),
                    trajectory_aux_weight=float(getattr(
                        self.cfg, 'TRAJECTORY_BOM_AUX_WEIGHT', 0.0)),
                    late_trajectory_weight=float(getattr(
                        self.cfg, 'LATE_TRAJECTORY_WEIGHT', 0.0)))
                # JAAD's FMSE/CFMSE are final-frame metrics.  The legacy
                # trajectory term sums 45 steps, so expose a configurable
                # endpoint weight rather than letting long-horizon accuracy
                # be dominated by short/intermediate reconstruction terms.
                loss_goal = float(getattr(self.cfg, 'GOAL_LOSS_WEIGHT', 1.0)) * loss_goal
                metric_weight = float(getattr(self.cfg, 'BBOX_METRIC_AUX_WEIGHT', 0.0))
                if metric_weight > 0:
                    # The scale maps normalized bbox RMSE (~1e-2) to the
                    # legacy 45-step L2 reconstruction scale.
                    loss_traj = loss_traj + metric_weight * 30.0 * bbox_metric_surrogate(
                        pred_traj, target_y)
                head_losses.append((loss_goal, loss_traj, KLD))
        pred_goal = torch.cat(all_goals, dim=1)
        pred_traj = torch.cat(all_trajs, dim=2)
        if head_losses:
            loss_dict = {
                'loss_goal': torch.stack([v[0] for v in head_losses]).mean(),
                'loss_traj': torch.stack([v[1] for v in head_losses]).mean(),
                'loss_kld': torch.stack([v[2] for v in head_losses]).mean(),
            }
            if self.training and self.visual_aux_head is not None:
                # Separate loss key: the main trajectory objective is unchanged.
                # No same-sample target is passed to any observed RGB encoder.
                loss_dict['loss_visual_aux'] = self.visual_aux_weight*self.visual_auxiliary_loss(
                    scene_feature, input_x, target_y)
        else:
            loss_dict = {}
  
        return pred_goal, pred_traj, loss_dict, None, None

    def pred_future_traj(self, dec_h, G, head=None):
        '''
        use a bidirectional GRU decoder to plan the path.
        Params:
            dec_h: (Batch, hidden_dim) if not using Z in decoding, otherwise (Batch, K, dim) 
            G: (Batch, K, pred_dim)
        Returns:
            backward_outputs: (Batch, T, K, pred_dim)
        '''
        pred_len = self.cfg.PRED_LEN

        module = (lambda name: getattr(self, name) if head is None else head[name])
        enc_h_to_forward_h = module('enc_h_to_forward_h')
        traj_dec_input_forward = module('traj_dec_input_forward')
        traj_dec_forward = module('traj_dec_forward')
        enc_h_to_back_h = module('enc_h_to_back_h')
        traj_dec_input_backward = module('traj_dec_input_backward')
        traj_dec_backward = module('traj_dec_backward')
        traj_output = module('traj_output')
        K = G.shape[1]
        forward_mode_input = backward_mode_input = None
        if self.mode_conditioning and self.mode_direct_decoder_bias and head is None:
            mode = self.mode_embeddings[:K].to(device=G.device, dtype=G.dtype)
            if dec_h.dim() == 2:
                dec_h = dec_h.unsqueeze(1).expand(-1, K, -1)
            dec_h = dec_h + mode.unsqueeze(0)
            if self.mode_step_conditioning:
                batch = G.shape[0]
                forward_mode_input = self.mode_to_forward_input(mode).unsqueeze(0)
                forward_mode_input = forward_mode_input.expand(batch, -1, -1).reshape(-1, self.cfg.DEC_INPUT_SIZE)
                backward_mode_input = self.mode_to_backward_input(mode).unsqueeze(0)
                backward_mode_input = backward_mode_input.expand(batch, -1, -1).reshape(-1, self.cfg.DEC_INPUT_SIZE)
        # 1. run forward
        forward_outputs = []
        forward_h = enc_h_to_forward_h(dec_h)
        if len(forward_h.shape) == 2:
            forward_h = forward_h.unsqueeze(1).repeat(1, K, 1)
        forward_h = forward_h.view(-1, forward_h.shape[-1])
        forward_input = traj_dec_input_forward(forward_h)
        if forward_mode_input is not None:
            forward_input = forward_input + forward_mode_input
        for t in range(pred_len): # the last step is the goal, no need to predict
            forward_h = traj_dec_forward(forward_input, forward_h)
            forward_input = traj_dec_input_forward(forward_h)
            if forward_mode_input is not None:
                forward_input = forward_input + forward_mode_input
            forward_outputs.append(forward_h)
        
        forward_outputs = torch.stack(forward_outputs, dim=1)
        
        # 2. run backward on all samples
        backward_outputs = []
        backward_h = enc_h_to_back_h(dec_h)
        if len(dec_h.shape) == 2:
            backward_h = backward_h.unsqueeze(1).repeat(1, K, 1)
        backward_h = backward_h.view(-1, backward_h.shape[-1])
        backward_input = traj_dec_input_backward(G)#torch.cat([G])
        backward_input = backward_input.view(-1, backward_input.shape[-1])
        if backward_mode_input is not None:
            backward_input = backward_input + backward_mode_input
        
        for t in range(pred_len-1, -1, -1):
            backward_h = traj_dec_backward(backward_input, backward_h)
            output = traj_output(torch.cat([backward_h, forward_outputs[:, t]], dim=-1))
            backward_input = traj_dec_input_backward(output)
            if backward_mode_input is not None:
                backward_input = backward_input + backward_mode_input
            backward_outputs.append(output.view(-1, K, output.shape[-1]))
        
        # inverse because this is backward 
        backward_outputs = backward_outputs[::-1]
        backward_outputs = torch.stack(backward_outputs, dim=1)
        
        return backward_outputs
