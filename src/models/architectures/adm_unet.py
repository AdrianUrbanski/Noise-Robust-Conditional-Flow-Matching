"""ADM / Dhariwal-Nichol U-Net (a port of openai/guided-diffusion's UNetModel).

This is a drop-in replacement for :class:`DDPMppUNet`: same constructor kwargs and
the same ``forward(x, t, score_condition=None) -> {'velocity', 'score'}`` contract,
so :class:`~src.models.cfm.CFMModel` (and the correction subclasses) use it unchanged.

Relative to the repo's compact DDPM++ backbone, this adds the three architectural
features that make it "ADM": scale-shift (FiLM) conditioning in the residual blocks,
multi-head self-attention, and BigGAN-style residual up/down-sampling blocks. It is
used to reproduce the CIFAR-10 setup of Lipman et al. (ICLR 2023), which trained on
the Dhariwal & Nichol U-Net.

Caveats: this is *faithful but not byte-identical* to the reference TensorFlow/PyTorch
guided-diffusion model (weight-init details differ slightly). Attention uses
``F.scaled_dot_product_attention``, whose fp32 accumulation subsumes the reference
implementation's float32 softmax upcast.
The continuous time ``t`` in [0, 1] is fed directly into the same
:class:`SinusoidalTimeEmbedding` the rest of the repo uses (no x1000 scaling), so time
conditioning matches the other backbones. With ``num_head_channels=64`` the 512-channel
bottleneck uses 8 attention heads (not the nominal "4" of Table 3 — this is the standard
behaviour of the ADM CIFAR config, which sets ``num_head_channels``).
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.models.architectures.ddpmpp import SinusoidalTimeEmbedding, default_attn_resolutions


def zero_module(module: nn.Module) -> nn.Module:
    """Zero-initialise a module's parameters (used for the residual/out convs)."""
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


def normalization(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, channels), channels, eps=1e-6)


class Upsample(nn.Module):
    """Nearest ×2 upsample, optionally followed by a 3×3 conv."""

    def __init__(self, channels: int, use_conv: bool) -> None:
        super().__init__()
        self.use_conv = use_conv
        if use_conv:
            self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """Strided 3×3 conv (use_conv) or average-pool ×½ downsample."""

    def __init__(self, channels: int, use_conv: bool) -> None:
        super().__init__()
        if use_conv:
            self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        else:
            self.op = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class ResBlock(nn.Module):
    """ADM residual block with optional scale-shift norm and residual resampling."""

    def __init__(
        self,
        channels: int,
        emb_channels: int,
        out_channels: int | None = None,
        dropout: float = 0.0,
        use_conv_skip: bool = False,
        use_scale_shift_norm: bool = True,
        up: bool = False,
        down: bool = False,
    ) -> None:
        super().__init__()
        out_channels = out_channels or channels
        self.out_channels = out_channels
        self.use_scale_shift_norm = use_scale_shift_norm
        self.updown = up or down

        self.in_norm = normalization(channels)
        self.in_conv = nn.Conv2d(channels, out_channels, 3, padding=1)

        if up:
            self.h_upd = Upsample(channels, use_conv=False)
            self.x_upd = Upsample(channels, use_conv=False)
        elif down:
            self.h_upd = Downsample(channels, use_conv=False)
            self.x_upd = Downsample(channels, use_conv=False)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * out_channels if use_scale_shift_norm else out_channels),
        )

        self.out_norm = normalization(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.out_conv = zero_module(nn.Conv2d(out_channels, out_channels, 3, padding=1))

        if out_channels == channels:
            self.skip = nn.Identity()
        elif use_conv_skip:
            self.skip = nn.Conv2d(channels, out_channels, 3, padding=1)
        else:
            self.skip = nn.Conv2d(channels, out_channels, 1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.updown:
            h = F.silu(self.in_norm(x))
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = self.in_conv(h)
        else:
            h = self.in_conv(F.silu(self.in_norm(x)))

        emb_out = self.emb_layers(emb)[:, :, None, None]
        if self.use_scale_shift_norm:
            scale, shift = emb_out.chunk(2, dim=1)
            h = self.out_norm(h) * (1 + scale) + shift
            h = self.out_conv(self.dropout(F.silu(h)))
        else:
            h = h + emb_out
            h = self.out_conv(self.dropout(F.silu(self.out_norm(h))))

        return self.skip(x) + h


class AttentionBlock(nn.Module):
    """Multi-head self-attention over the spatial dimension (guided-diffusion QKV)."""

    def __init__(self, channels: int, num_heads: int = 4, num_head_channels: int | None = 64) -> None:
        super().__init__()
        if num_head_channels is not None and num_head_channels > 0:
            assert channels % num_head_channels == 0, (
                f"channels {channels} not divisible by num_head_channels {num_head_channels}"
            )
            self.num_heads = channels // num_head_channels
        else:
            self.num_heads = num_heads
        self.norm = normalization(channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out = zero_module(nn.Conv1d(channels, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_flat = x.reshape(b, c, h * w)
        qkv = self.qkv(self.norm(x_flat))  # (b, 3c, hw)

        ch = c // self.num_heads
        q, k, v = qkv.reshape(b * self.num_heads, 3 * ch, h * w).chunk(3, dim=1)
        # SDPA's default scale (1/sqrt(ch)) matches the qkv layout above; fused
        # kernels accumulate in fp32, avoiding low-precision logit overflow, and
        # never materialize the (b*heads, hw, hw) attention matrix.
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )  # (b*heads, hw, ch)
        out = out.transpose(1, 2).reshape(b, c, h * w)

        out = self.proj_out(out)
        return (x_flat + out).reshape(b, c, h, w)


class ADMUNet(nn.Module):
    """ADM / Dhariwal-Nichol U-Net; drop-in for :class:`DDPMppUNet`."""

    def __init__(
        self,
        in_channels: int,
        image_size: int,
        base_channels: int = 256,
        channel_mults: Sequence[int] = (1, 2, 2, 2),
        num_res_blocks: int = 2,
        dropout: float = 0.0,
        attn_resolutions: Sequence[int] | None = None,
        num_heads: int = 4,
        num_head_channels: int | None = 64,
        use_scale_shift_norm: bool = True,
        resblock_updown: bool = True,
        two_head: bool = False,
        score_conditioned: bool = False,
        score_skip_input: bool = False,
        score_out_channels: int | None = None,
        vel_out_channels: int | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.image_size = image_size
        self.base_channels = base_channels
        self.channel_mults = list(channel_mults)
        self.num_res_blocks = num_res_blocks
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.use_scale_shift_norm = use_scale_shift_norm
        self.resblock_updown = resblock_updown
        self.two_head = two_head
        self.score_conditioned = bool(score_conditioned and two_head)
        self.score_skip_input = bool(score_skip_input and two_head)
        self.score_out_channels = int(score_out_channels or in_channels)
        self.vel_out_channels = int(vel_out_channels or in_channels)
        self.gradient_checkpointing = bool(gradient_checkpointing)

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

        def attn(ch: int) -> nn.Module:
            return AttentionBlock(ch, num_heads=num_heads, num_head_channels=num_head_channels)

        self.input_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        downs = []
        ch = base_channels
        curr_res = image_size
        hs_channels = [ch]
        for level, mult in enumerate(self.channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                block = ResBlock(ch, time_dim, out_channels=out_ch, dropout=dropout,
                                 use_scale_shift_norm=use_scale_shift_norm)
                a = attn(out_ch) if curr_res in attn_resolutions else nn.Identity()
                downs.append(nn.ModuleList([block, a]))
                ch = out_ch
                hs_channels.append(ch)
            if level != len(self.channel_mults) - 1:
                if resblock_updown:
                    resample = ResBlock(ch, time_dim, out_channels=ch, dropout=dropout,
                                        use_scale_shift_norm=use_scale_shift_norm, down=True)
                else:
                    resample = Downsample(ch, use_conv=True)
                downs.append(nn.ModuleList([resample]))
                curr_res //= 2
                hs_channels.append(ch)
        self.downs = nn.ModuleList(downs)

        self.mid = nn.ModuleList([
            ResBlock(ch, time_dim, dropout=dropout, use_scale_shift_norm=use_scale_shift_norm),
            attn(ch),
            ResBlock(ch, time_dim, dropout=dropout, use_scale_shift_norm=use_scale_shift_norm),
        ])

        ups = []
        for level, mult in reversed(list(enumerate(self.channel_mults))):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks + 1):
                skip_ch = hs_channels.pop()
                block = ResBlock(ch + skip_ch, time_dim, out_channels=out_ch, dropout=dropout,
                                 use_scale_shift_norm=use_scale_shift_norm)
                a = attn(out_ch) if curr_res in attn_resolutions else nn.Identity()
                ups.append(nn.ModuleList([block, a]))
                ch = out_ch
            if level != 0:
                if resblock_updown:
                    resample = ResBlock(ch, time_dim, out_channels=ch, dropout=dropout,
                                        use_scale_shift_norm=use_scale_shift_norm, up=True)
                else:
                    resample = Upsample(ch, use_conv=True)
                ups.append(nn.ModuleList([resample]))
                curr_res *= 2
        self.ups = nn.ModuleList(ups)

        self.out_norm = normalization(ch)
        self.vel_head = zero_module(nn.Conv2d(ch, self.vel_out_channels, 3, padding=1))
        if two_head:
            self.score_head = zero_module(nn.Conv2d(ch, self.score_out_channels, 3, padding=1))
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
                raise RuntimeError("score_condition was provided but this model was not built for score conditioning.")
            temb = temb + self.score_cond_embed(score_condition)

        h = self.input_conv(x)
        hs = [h]
        for module in self.downs:
            if len(module) == 1:  # resample (ResBlock when resblock_updown else Down/Upsample)
                if isinstance(module[0], ResBlock):
                    h = self._run_layer(module[0], h, temb)
                else:
                    h = self._run_layer(module[0], h)
            else:
                h = self._run_layer(module[0], h, temb)
                h = self._run_layer(module[1], h)
            hs.append(h)

        h = self._run_layer(self.mid[0], h, temb)
        h = self._run_layer(self.mid[1], h)
        h = self._run_layer(self.mid[2], h, temb)

        for module in self.ups:
            if len(module) == 1:  # resample
                if isinstance(module[0], ResBlock):
                    h = self._run_layer(module[0], h, temb)
                else:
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
        return {"velocity": self.vel_head(h), "score": score}

    def velocity(self, x: torch.Tensor, t: torch.Tensor, score_condition: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward(x, t, score_condition=score_condition)["velocity"]

    def score(self, x: torch.Tensor, t: torch.Tensor, score_condition: torch.Tensor | None = None) -> torch.Tensor:
        if self.score_head is None:
            raise RuntimeError("This model was created without a score head.")
        out = self.forward(x, t, score_condition=score_condition)["score"]
        assert out is not None
        return out
