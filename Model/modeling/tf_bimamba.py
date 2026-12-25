"""Time-frequency bidirectional Mamba history encoder for BiTraP.

This module deliberately encodes only the observed bounding-box sequence.
BiTraP's goal posterior and bidirectional GRUCell decoder remain untouched:
they are part of its conditional trajectory-generation mechanism, whereas the
GRU replaced here is only the history feature extractor.
"""

from __future__ import annotations

import math
import importlib.util
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _TorchMamba2(nn.Module):
    """Small, differentiable selective SSM fallback for native Windows."""

    def __init__(self, d_model: int, d_state: int = 64, expand: int = 2,
                 conv_kernel: int = 4) -> None:
        super().__init__()
        self.d_model, self.d_state = int(d_model), int(d_state)
        self.d_inner = self.d_model * int(expand)
        self.dt_rank = max(1, math.ceil(self.d_model / 16))
        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, conv_kernel,
                              groups=self.d_inner)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state,
                                bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        # A default Linear bias gives softplus(dt) ~= 0.69.  With A <= -1,
        # that erases most state in one or two frames.  Mamba initializes dt
        # in a small positive range so an SSM can retain a 15-frame history.
        dt_init_std = self.dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.empty(self.d_inner).uniform_(math.log(1e-3), math.log(1e-1)))
        inverse_softplus_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inverse_softplus_dt)
        self.A_log = nn.Parameter(
            torch.arange(1, self.d_state + 1, dtype=torch.float32).log()
            .unsqueeze(0).repeat(self.d_inner, 1)
        )
        self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected [B,T,{self.d_model}], got {tuple(hidden_states.shape)}"
            )
        batch, length, _ = hidden_states.shape
        x, gate = self.in_proj(hidden_states).chunk(2, dim=-1)
        x = self.conv(F.pad(x.transpose(1, 2), (self.conv.kernel_size[0] - 1, 0)))
        x = F.silu(x.transpose(1, 2))
        dt_features, b_coeff, c_coeff = torch.split(
            self.x_proj(x), (self.dt_rank, self.d_state, self.d_state), dim=-1
        )
        dt = F.softplus(self.dt_proj(dt_features)).float().clamp(max=20.0)
        a = -torch.exp(self.A_log.float())
        state = torch.zeros(batch, self.d_inner, self.d_state,
                            device=x.device, dtype=torch.float32)
        outputs = []
        for timestep in range(length):
            delta = dt[:, timestep].unsqueeze(-1)
            state = torch.exp(delta * a.unsqueeze(0)) * state + (
                delta * x[:, timestep].float().unsqueeze(-1)
                * b_coeff[:, timestep].float().unsqueeze(1)
            )
            y = (state * c_coeff[:, timestep].float().unsqueeze(1)).sum(dim=-1)
            outputs.append(y + self.D.unsqueeze(0) * x[:, timestep].float())
        y = torch.stack(outputs, dim=1) * F.silu(gate).float()
        return self.out_proj(y.to(hidden_states.dtype))


@lru_cache(maxsize=4)
def _load_nd_mamba2(source: str):
    path = Path(source).resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Nd-Mamba2 source not found: {path}')
    spec = importlib.util.spec_from_file_location('femamba_external_nd_mamba2', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Nd-Mamba2 source: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Mamba2


class _MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int, expand: int,
                 backend: str = 'default', nd_source: str = '',
                 chunk_size: int = 15) -> None:
        super().__init__()
        if backend == 'nd_mamba2':
            if not nd_source:
                raise ValueError('nd_mamba2 backend requires MOTION_ND_MAMBA_SOURCE')
            if chunk_size <= 0 or 15 % chunk_size:
                raise ValueError('Nd-Mamba2 chunk size must divide the 15-frame observation window')
            self.block = _load_nd_mamba2(nd_source)(
                d_model=d_model, d_state=d_state, expand=expand,
                chunk_size=chunk_size)
            return
        if backend != 'default':
            raise ValueError(f'Unsupported Mamba backend: {backend}')
        try:
            from mamba_ssm import Mamba2
        except Exception:
            self.block = _TorchMamba2(d_model, d_state=d_state, expand=expand)
        else:
            self.block = Mamba2(d_model=d_model, d_state=d_state, expand=expand,
                                headdim=min(64, d_model), chunk_size=64)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class TimeFrequencyBiMambaHistoryEncoder(nn.Module):
    """Encode normalized ``cx, cy, w, h`` observations into BiTraP features."""

    def __init__(self, hidden_size: int, input_normalization: str = "zero-one",
                 d_state: int = 64, expand: int = 2, spectral_hidden_dim: int = 64,
                 attention_heads: int = 4, dropout: float = 0.0,
                 eps: float = 1e-6, legacy_implementation: bool = False,
                 frequency_fusion: str = 'scalar_zero',
                 spectral_ablation: str = 'full',
                 temporal_backbone: str = 'bi_mamba',
                 temporal_hidden_size: int | None = None,
                 temporal_mamba_d_state: int | None = None,
                 temporal_mamba_expand: int | None = None,
                 temporal_transformer_ffn: int = 1024,
                 temporal_transformer_layers: int = 1,
                 temporal_mamba_backend: str = 'default',
                 nd_mamba_source: str = '',
                 temporal_mamba_chunk_size: int = 15) -> None:
        super().__init__()
        if hidden_size % attention_heads:
            raise ValueError("hidden_size must be divisible by attention_heads")
        if input_normalization not in {"zero-one", "plus-minus-one"}:
            raise ValueError(
                "TimeFrequencyBiMambaHistoryEncoder requires normalized boxes "
                "(zero-one or plus-minus-one)."
            )
        self.input_normalization, self.eps = input_normalization, eps
        self.legacy_implementation = legacy_implementation
        if frequency_fusion not in {'scalar_zero', 'channel_gate', 'input_gate',
                                    'paper_cross_attention', 'residual_cross_attention'}:
            raise ValueError(f'Unsupported frequency_fusion: {frequency_fusion}')
        self.frequency_fusion = frequency_fusion
        if spectral_ablation not in {'full', 'temporal_only', 'temporal_mlp',
                                     'fft_no_gate', 'channel_gate', 'spectral_gate'}:
            raise ValueError(f'Unsupported spectral_ablation: {spectral_ablation}')
        if spectral_ablation != 'full' and frequency_fusion != 'paper_cross_attention':
            raise ValueError('Spectral ablations require paper_cross_attention fusion.')
        self.spectral_ablation = spectral_ablation
        self.temporal_backbone = temporal_backbone
        valid_temporal_backbones = {'lstm', 'bi_lstm', 'transformer',
                                    'mamba', 'matched_mamba', 'bi_mamba'}
        if temporal_backbone not in valid_temporal_backbones:
            raise ValueError(f'Unsupported temporal_backbone: {temporal_backbone}')
        self.motion_projection = nn.Sequential(nn.Linear(8, hidden_size), nn.GELU())
        self.forward_mamba = self.backward_mamba = self.second_mamba = None
        self.temporal_rnn = self.temporal_transformer = None
        self.temporal_position = None
        self.bidirectional_projection = None
        effective_state = d_state if temporal_mamba_d_state is None else temporal_mamba_d_state
        effective_expand = expand if temporal_mamba_expand is None else temporal_mamba_expand
        if temporal_backbone in {'bi_mamba', 'mamba', 'matched_mamba'}:
            mamba_options = dict(backend=temporal_mamba_backend,
                                 nd_source=nd_mamba_source,
                                 chunk_size=temporal_mamba_chunk_size)
            self.forward_mamba = _MambaBlock(hidden_size, effective_state,
                                              effective_expand, **mamba_options)
            if temporal_backbone == 'bi_mamba':
                self.backward_mamba = _MambaBlock(hidden_size, effective_state,
                                                   effective_expand, **mamba_options)
                self.bidirectional_projection = nn.Linear(2 * hidden_size, hidden_size)
            elif temporal_backbone == 'matched_mamba':
                # Same two independent Mamba blocks and same 2d -> d
                # projection as Bi-Mamba. Both process the identical history
                # in chronological order, so only scan direction differs.
                self.second_mamba = _MambaBlock(hidden_size, effective_state,
                                                 effective_expand, **mamba_options)
                self.bidirectional_projection = nn.Linear(2 * hidden_size, hidden_size)
            else:
                self.bidirectional_projection = nn.Linear(hidden_size, hidden_size)
        elif temporal_backbone in {'lstm', 'bi_lstm'}:
            rnn_hidden = hidden_size if temporal_hidden_size is None else temporal_hidden_size
            if rnn_hidden <= 0:
                raise ValueError('temporal_hidden_size must be positive')
            bidirectional = temporal_backbone == 'bi_lstm'
            self.temporal_rnn = nn.LSTM(hidden_size, rnn_hidden, batch_first=True,
                                        bidirectional=bidirectional)
            self.bidirectional_projection = nn.Linear(
                rnn_hidden * (2 if bidirectional else 1), hidden_size)
        else:
            if temporal_transformer_ffn <= 0 or temporal_transformer_layers <= 0:
                raise ValueError('Transformer FFN width and layer count must be positive')
            self.temporal_position = nn.Parameter(torch.zeros(1, 15, hidden_size))
            nn.init.trunc_normal_(self.temporal_position, std=0.02)
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_size, nhead=attention_heads,
                dim_feedforward=temporal_transformer_ffn, dropout=dropout,
                activation='gelu', batch_first=True, norm_first=True)
            self.temporal_transformer = nn.TransformerEncoder(
                layer, num_layers=temporal_transformer_layers,
                enable_nested_tensor=False)
            self.bidirectional_projection = nn.Linear(hidden_size, hidden_size)
        self.time_norm = nn.LayerNorm(hidden_size)
        self.spectral_gate = nn.Sequential(
            nn.Linear(12, spectral_hidden_dim), nn.GELU(),
            nn.Linear(spectral_hidden_dim, 4),
        )
        # Identity gate at initialization: 1 + tanh(0) == 1.
        nn.init.zeros_(self.spectral_gate[-1].weight)
        nn.init.zeros_(self.spectral_gate[-1].bias)
        if spectral_ablation == 'channel_gate':
            # One coefficient per motion channel and sample, shared by all
            # frequency bins. Preserve the initialization of shared modules
            # across variants with the same training seed.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20261013)
                self.spectral_channel_gate = nn.Sequential(
                    nn.Linear(12, spectral_hidden_dim), nn.GELU(),
                    nn.Linear(spectral_hidden_dim, 4),
                )
            nn.init.zeros_(self.spectral_channel_gate[-1].weight)
            nn.init.zeros_(self.spectral_channel_gate[-1].bias)
        self.frequency_projection = nn.Sequential(nn.Linear(4, hidden_size), nn.GELU())
        self.cross_domain_attention = nn.MultiheadAttention(
            hidden_size, attention_heads, batch_first=True
        )
        if frequency_fusion == 'residual_cross_attention':
            # Keep the aligned spectral residual that E uses. The attention
            # path learns a bounded correction, starting close to E rather
            # than replacing useful frame-aligned features at random init.
            self.cross_attention_correction_scale = nn.Parameter(torch.tensor(0.05))
        if not legacy_implementation and frequency_fusion == 'scalar_zero':
            # Cross-domain attention is an adapter: begin as an exact zero
            # residual instead of injecting random features into the time path.
            self.frequency_residual_scale = nn.Parameter(torch.zeros(()))
            # The original decoder consumes the final token.  For a
            # bidirectional causal scan, full backward history is at index 0.
            self.endpoint_projection = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            nn.init.zeros_(self.endpoint_projection.weight)
        elif not legacy_implementation and frequency_fusion == 'channel_gate':
            # Per-channel gates remain active from the first iteration (about
            # 12%), so the spectrum receives useful gradients rather than
            # being globally switched off by a single scalar.
            self.frequency_gate = nn.Linear(2 * hidden_size, hidden_size)
            nn.init.zeros_(self.frequency_gate.weight)
            nn.init.constant_(self.frequency_gate.bias, -2.0)
            self.endpoint_projection = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            nn.init.zeros_(self.endpoint_projection.weight)
        elif not legacy_implementation and frequency_fusion == 'input_gate':
            # Inject reconstructed spectral motion before both temporal scans.
            # Unlike the old zero-scaled output adapter, this lets frequency
            # information shape the state transitions themselves.
            self.input_frequency_gate = nn.Linear(2 * hidden_size, hidden_size)
            nn.init.zeros_(self.input_frequency_gate.weight)
            nn.init.constant_(self.input_frequency_gate.bias, -1.5)
            self.endpoint_projection = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            nn.init.zeros_(self.endpoint_projection.weight)
        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(hidden_size)

    def _representation(self, boxes: Tensor) -> tuple[Tensor, Tensor]:
        if boxes.ndim != 3 or boxes.shape[-1] != 4:
            raise ValueError(f"Expected boxes [B,T,4], got {tuple(boxes.shape)}")
        # Both supported BiTraP normalizations map coordinates and sizes to
        # [0, 1] before applying log-size, matching the paper's representation.
        q_linear = (boxes + 1.0) * 0.5 if self.input_normalization == "plus-minus-one" else boxes
        q = torch.cat((q_linear[..., :2], q_linear[..., 2:].clamp_min(self.eps).log()), dim=-1)
        delta = torch.zeros_like(q)
        delta[:, 1:] = q[:, 1:] - q[:, :-1]
        return q, delta

    def temporal_branch(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Return observed-time features and endpoint context, both [B,T,d]/[B,d]."""
        forward = backward = matched_endpoint_pair = None
        if self.temporal_backbone == 'bi_mamba':
            forward = self.forward_mamba(z)
            backward = torch.flip(self.backward_mamba(torch.flip(z, dims=(1,))), dims=(1,))
            temporal = torch.cat((forward, backward), dim=-1)
        elif self.temporal_backbone == 'matched_mamba':
            first = self.forward_mamba(z)
            second = self.second_mamba(z)
            temporal = torch.cat((first, second), dim=-1)
            matched_endpoint_pair = torch.cat((first[:, -1], second[:, -1]), dim=-1)
        elif self.temporal_backbone == 'mamba':
            temporal = self.forward_mamba(z)
        elif self.temporal_backbone in {'lstm', 'bi_lstm'}:
            temporal, _ = self.temporal_rnn(z)
        else:
            if z.shape[1] > self.temporal_position.shape[1]:
                raise ValueError('Transformer position table is shorter than the observation window')
            # Full self-attention over observed frames; no causal mask and no
            # future-prediction tokens are supplied to this encoder.
            temporal = self.temporal_transformer(z + self.temporal_position[:, :z.shape[1]])
        h_time = self.time_norm(self.bidirectional_projection(temporal) + z)
        if forward is not None and backward is not None:
            endpoint_pair = torch.cat((forward[:, -1], backward[:, 0]), dim=-1)
        elif matched_endpoint_pair is not None:
            endpoint_pair = matched_endpoint_pair
        else:
            endpoint_pair = torch.cat((h_time[:, -1], h_time[:, 0]), dim=-1)
        endpoint_context = self.endpoint_projection(endpoint_pair) if hasattr(
            self, 'endpoint_projection') else torch.zeros_like(h_time[:, -1])
        return h_time, endpoint_context

    def forward(self, boxes: Tensor) -> Tensor:
        q, delta = self._representation(boxes)
        motion = torch.cat((q, delta), dim=-1)
        z = self.motion_projection(motion)

        h_freq = None
        if self.spectral_ablation != 'temporal_only':
            centered_delta = delta.float() - delta.float().mean(dim=1, keepdim=True)
            if self.spectral_ablation == 'temporal_mlp':
                # Same projection as the identity-FFT control. FFT followed
                # immediately by inverse FFT is mathematically the identity.
                reconstructed = centered_delta
            else:
                spectrum = torch.fft.rfft(centered_delta, dim=1, norm="ortho")
                if self.spectral_ablation == 'fft_no_gate':
                    enhanced = spectrum
                else:
                    magnitude = spectrum.abs()
                    descriptor = torch.cat((torch.log1p(magnitude),
                                            spectrum.real / (magnitude + self.eps),
                                            spectrum.imag / (magnitude + self.eps)), dim=-1)
                    if self.spectral_ablation == 'channel_gate':
                        gate = 1.0 + torch.tanh(
                            self.spectral_channel_gate(descriptor.mean(dim=1, keepdim=True)))
                    else:
                        gate = 1.0 + torch.tanh(self.spectral_gate(descriptor))
                    enhanced = spectrum * gate
                reconstructed = torch.fft.irfft(enhanced, n=boxes.shape[1], dim=1, norm="ortho")
            h_freq = self.frequency_projection(reconstructed.to(boxes.dtype))
        if not self.legacy_implementation and self.frequency_fusion == 'input_gate':
            input_gate = torch.sigmoid(self.input_frequency_gate(torch.cat((z, h_freq), dim=-1)))
            z = z + input_gate * h_freq
        h_time, endpoint_context = self.temporal_branch(z)

        if self.spectral_ablation == 'temporal_only':
            return self.output_norm(h_time)
        if self.spectral_ablation in {'temporal_mlp', 'fft_no_gate',
                                      'channel_gate', 'spectral_gate'}:
            return self.output_norm(h_time + self.dropout(h_freq))
        h_tf, _ = self.cross_domain_attention(h_time, h_freq, h_freq, need_weights=False)
        if self.frequency_fusion == 'residual_cross_attention':
            aligned_spectral = self.dropout(h_freq)
            attended_spectral = self.dropout(h_tf)
            mix = torch.tanh(self.cross_attention_correction_scale)
            return self.output_norm(
                h_time + aligned_spectral + mix * (attended_spectral - aligned_spectral)
            )
        if self.legacy_implementation or self.frequency_fusion == 'paper_cross_attention':
            # Paper Sec. 3.4.4: parallel temporal/spectral streams followed by
            # Q=Htime, K=V=Hfreq and LN(Htime + attention). No input-frequency
            # gate, learned residual scale, or extra endpoint projection.
            return self.output_norm(h_time + self.dropout(h_tf))
        if self.frequency_fusion == 'scalar_zero':
            frequency_residual = self.frequency_residual_scale * self.dropout(h_tf)
        elif self.frequency_fusion == 'channel_gate':
            gate = torch.sigmoid(self.frequency_gate(torch.cat((h_time, h_tf), dim=-1)))
            frequency_residual = gate * self.dropout(h_tf)
        else:
            frequency_residual = torch.zeros_like(h_time)
        h_motion = self.output_norm(h_time + frequency_residual)
        final_token = h_motion[:, -1] + endpoint_context
        return torch.cat((h_motion[:, :-1], final_token.unsqueeze(1)), dim=1)


__all__ = ["TimeFrequencyBiMambaHistoryEncoder"]
