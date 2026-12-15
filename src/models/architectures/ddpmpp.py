from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def default_attn_resolutions(image_size: int) -> list[int]:
    if image_size <= 32:
        return [16]
    return [16, 8]


def _validate_resample_gain(max_gain: float | None) -> float | None:
    if max_gain is None:
        return None
    max_gain = float(max_gain)
    if not math.isfinite(max_gain) or max_gain <= 0:
        raise ValueError('max_resample_gain must be finite and positive, or None.')
    return max_gain


def _limit_rms_gain(output: torch.Tensor, reference: torch.Tensor, max_gain: float) -> torch.Tensor:
    """Limit each sample's amplification without clipping its individual features.

    FP32 norm reductions remain differentiable and avoid materializing full FP32
    squared activation tensors. The scale is independent of other batch members.
    vector_norm also has a defined zero gradient at zero, unlike sqrt(mean(x*x)).
    """
    dims = tuple(range(1, output.ndim))
    output_rms = torch.linalg.vector_norm(output, dim=dims, keepdim=True, dtype=torch.float32)
    output_rms = output_rms / math.sqrt(output[0].numel())
    reference_rms = torch.linalg.vector_norm(reference, dim=dims, keepdim=True, dtype=torch.float32)
    reference_rms = reference_rms / math.sqrt(reference[0].numel())
    scale = (max_gain * reference_rms / output_rms.clamp_min(1e-12)).clamp(max=1.0)
    return output * scale.to(dtype=output.dtype)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        emb_ch: int,
        dropout: float = 0.0,
        groups: int = 32,
        max_resample_gain: float | None = None,
    ) -> None:
        super().__init__()
        self.max_resample_gain = _validate_resample_gain(max_resample_gain)
        self.norm1 = nn.GroupNorm(min(groups, in_ch), in_ch, eps=1e-6)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_ch, out_ch),
        )
        self.norm2 = nn.GroupNorm(min(groups, out_ch), out_ch, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(temb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        skip = self.skip(x)
        if self.max_resample_gain is not None and isinstance(self.skip, nn.Conv2d):
            skip = _limit_rms_gain(skip, x, self.max_resample_gain)
        return h + skip


class AttnBlock(nn.Module):
    def __init__(self, ch: int, groups: int = 32) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(min(groups, ch), ch, eps=1e-6)
        self.q = nn.Conv2d(ch, ch, 1)
        self.k = nn.Conv2d(ch, ch, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        h_ = self.norm(x)
        q = self.q(h_).reshape(b, c, h * w).transpose(1, 2)
        k = self.k(h_).reshape(b, c, h * w)
        w_ = torch.bmm(q, k) * (c ** -0.5)
        w_ = torch.softmax(w_, dim=-1)
        v = self.v(h_).reshape(b, c, h * w).transpose(1, 2)
        h_ = torch.bmm(w_, v).transpose(1, 2).reshape(b, c, h, w)
        h_ = self.proj(h_)
        return x + h_


class Downsample(nn.Module):
    def __init__(self, ch: int, max_resample_gain: float | None = None) -> None:
        super().__init__()
        self.max_resample_gain = _validate_resample_gain(max_resample_gain)
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.conv(x)
        if self.max_resample_gain is not None:
            output = _limit_rms_gain(output, x, self.max_resample_gain)
        return output


class Upsample(nn.Module):
    def __init__(self, ch: int, max_resample_gain: float | None = None) -> None:
        super().__init__()
        self.max_resample_gain = _validate_resample_gain(max_resample_gain)
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.conv(F.interpolate(x, scale_factor=2, mode='nearest'))
        if self.max_resample_gain is not None:
            output = _limit_rms_gain(output, x, self.max_resample_gain)
        return output


class DDPMppUNet(nn.Module):
    """A compact DDPM++/NCSN++-style U-Net used as a generic CFM backbone."""

    def __init__(
        self,
        in_channels: int,
        image_size: int,
        base_channels: int = 128,
        channel_mults: Sequence[int] = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        dropout: float = 0.0,
        attn_resolutions: Sequence[int] | None = None,
        two_head: bool = False,
        score_conditioned: bool = False,
        score_skip_input: bool = False,
        score_out_channels: int | None = None,
        vel_out_channels: int | None = None,
        gradient_checkpointing: bool = False,
        max_resample_gain: float | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.base_channels = base_channels
        self.channel_mults = list(channel_mults)
        self.num_res_blocks = num_res_blocks
        self.two_head = two_head
        self.score_conditioned = bool(score_conditioned and two_head)
        self.score_skip_input = bool(score_skip_input and two_head)
        self.score_out_channels = int(score_out_channels or in_channels)
        self.vel_out_channels = int(vel_out_channels or in_channels)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.max_resample_gain = _validate_resample_gain(max_resample_gain)

        attn_resolutions = list(attn_resolutions or default_attn_resolutions(image_size))
        time_dim = base_channels * 4
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        if self.score_conditioned:
            self.score_cond_embed = nn.Sequential(
                SinusoidalTimeEmbedding(base_channels),
                nn.Linear(base_channels, time_dim),
                nn.SiLU(),
                nn.Linear(time_dim, time_dim),
            )
        else:
            self.score_cond_embed = None

        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        downs = []
        ch = base_channels
        curr_res = image_size
        hs_channels = [ch]
        for level, mult in enumerate(self.channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                block = ResBlock(ch, out_ch, time_dim, dropout=dropout,
                                 max_resample_gain=self.max_resample_gain)
                attn = AttnBlock(out_ch) if curr_res in attn_resolutions else nn.Identity()
                downs.append(nn.ModuleList([block, attn]))
                ch = out_ch
                hs_channels.append(ch)
            if level != len(self.channel_mults) - 1:
                downs.append(nn.ModuleList([Downsample(ch, max_resample_gain=self.max_resample_gain)]))
                curr_res //= 2
                hs_channels.append(ch)
        self.downs = nn.ModuleList(downs)

        self.mid = nn.ModuleList([
            ResBlock(ch, ch, time_dim, dropout=dropout, max_resample_gain=self.max_resample_gain),
            AttnBlock(ch),
            ResBlock(ch, ch, time_dim, dropout=dropout, max_resample_gain=self.max_resample_gain),
        ])

        ups = []
        for level, mult in reversed(list(enumerate(self.channel_mults))):
            out_ch = base_channels * mult
            for block_idx in range(num_res_blocks + 1):
                skip_ch = hs_channels.pop()
                block = ResBlock(ch + skip_ch, out_ch, time_dim, dropout=dropout,
                                 max_resample_gain=self.max_resample_gain)
                attn = AttnBlock(out_ch) if curr_res in attn_resolutions else nn.Identity()
                ups.append(nn.ModuleList([block, attn]))
                ch = out_ch
            if level != 0:
                ups.append(nn.ModuleList([Upsample(ch, max_resample_gain=self.max_resample_gain)]))
                curr_res *= 2
        self.ups = nn.ModuleList(ups)

        self.out_norm = nn.GroupNorm(min(32, ch), ch, eps=1e-6)
        self.vel_head = nn.Conv2d(ch, self.vel_out_channels, 3, padding=1)
        nn.init.zeros_(self.vel_head.weight)
        nn.init.zeros_(self.vel_head.bias)

        if two_head:
            self.score_head = nn.Conv2d(ch, self.score_out_channels, 3, padding=1)
            nn.init.zeros_(self.score_head.weight)
            nn.init.zeros_(self.score_head.bias)
        else:
            self.score_head = None

    def _run_layer(self, fn, *args):
        if self.gradient_checkpointing and self.training:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def trunk(self, x: torch.Tensor, t: torch.Tensor, score_condition: torch.Tensor | None = None) -> torch.Tensor:
        temb = self.time_embed(t)
        if score_condition is not None:
            if self.score_cond_embed is None:
                raise RuntimeError('score_condition was provided but this model was not built for score conditioning.')
            temb = temb + self.score_cond_embed(score_condition)
        h = self.input_conv(x)
        hs = [h]
        for module in self.downs:
            if len(module) == 1:
                h = self._run_layer(module[0], h)
            else:
                h = self._run_layer(module[0], h, temb)
                h = self._run_layer(module[1], h)
            hs.append(h)
        h = self._run_layer(self.mid[0], h, temb)
        h = self._run_layer(self.mid[1], h)
        h = self._run_layer(self.mid[2], h, temb)
        for module in self.ups:
            if len(module) == 1:
                h = self._run_layer(module[0], h)
            else:
                skip = hs.pop()
                h = torch.cat([h, skip], dim=1)
                h = self._run_layer(module[0], h, temb)
                h = self._run_layer(module[1], h)
        return F.silu(self.out_norm(h))

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        score_condition: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        h = self.trunk(x, t, score_condition=score_condition)
        score = self.score_head(h) if self.score_head is not None else None
        if score is not None and self.score_skip_input:
            score = x + score
        out = {
            'velocity': self.vel_head(h),
            'score': score,
        }
        return out

    def velocity(self, x: torch.Tensor, t: torch.Tensor, score_condition: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(x, t, score_condition=score_condition)['velocity']

    def score(self, x: torch.Tensor, t: torch.Tensor, score_condition: torch.Tensor | None = None) -> torch.Tensor:
        if self.score_head is None:
            raise RuntimeError('This model was created without a score head.')
        score = self.forward(x, t, score_condition=score_condition)['score']
        assert score is not None
        return score
