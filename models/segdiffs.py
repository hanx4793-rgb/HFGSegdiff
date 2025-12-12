import torch
from torch import nn
import torch.nn.functional as F
import math
from functools import partial
from typing import Optional, Sequence

from utils import default
from .blocks import ResnetBlock, Upsample, Downsample, Residual, PreNorm


__all__ = ["HFGSegdiff"]


# ------------------------------------------------------------
# Time Embeddings
# ------------------------------------------------------------
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        scale = math.log(10000) / (half_dim - 1)

        emb = torch.exp(torch.arange(half_dim, device=device) * -scale)
        emb = time[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


# ------------------------------------------------------------
# Haar Wavelet
# ------------------------------------------------------------
class HaarWaveletTransform(nn.Module):
    def __init__(self):
        super().__init__()
        base = torch.tensor([
            [[1, 1], [1, 1]],      # LL
            [[1, -1], [1, -1]],    # LH
            [[1, 1], [-1, -1]],    # HL
            [[1, -1], [-1, 1]]     # HH
        ], dtype=torch.float32).unsqueeze(1) / 2.0
        self.register_buffer('base_filter', base)

    def forward(self, x):
        B, C, H, W = x.shape

        if H % 2 or W % 2:
            x = F.pad(x, (0, W % 2, 0, H % 2))

        filters = self.base_filter.repeat(C, 1, 1, 1)
        out = F.conv2d(x, filters, stride=2, groups=C)
        out = out.view(B, C, 4, H // 2, W // 2)

        return out[:, :, 1:, :, :].reshape(B, -1, H // 2, W // 2)


# ------------------------------------------------------------
# High-Frequency Cross Attention Module (HFCAM)
# ------------------------------------------------------------
class HFCAM(nn.Module):
    def __init__(self, in_channels, cond_channels, num_heads=8):
        super().__init__()
        self.haar = HaarWaveletTransform()
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads

        self.q_proj = nn.Conv2d(cond_channels, in_channels, 1)
        self.k_proj = nn.Conv2d(3 * in_channels, in_channels, 1)
        self.v_proj = nn.Conv2d(in_channels, in_channels, 1)
        self.out_proj = nn.Conv2d(in_channels, in_channels, 1)

        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(self, x, compression_spectrum):
        B, C, H, W = x.shape

        x_high = self.haar(x)
        hH, hW = x_high.shape[-2:]

        compression_spectrum = F.interpolate(
            compression_spectrum, size=(hH, hW),
            mode='bilinear', align_corners=False
        )
        x_down = F.interpolate(
            x, size=(hH, hW),
            mode='bilinear', align_corners=False
        )

        Q = self.q_proj(compression_spectrum).view(B, self.num_heads, self.head_dim, -1)
        K = self.k_proj(x_high).view(B, self.num_heads, self.head_dim, -1)
        V = self.v_proj(x_down).view(B, self.num_heads, self.head_dim, -1)

        attn = torch.matmul(Q.transpose(2, 3), K) / (self.head_dim ** 0.5)
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, V.transpose(2, 3))
        out = out.transpose(2, 3).contiguous().view(B, -1, hH, hW)
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return self.out_proj(out)


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------
def autopad(k: int, p: Optional[int] = None, d: int = 1) -> int:
    return (k - 1) * d // 2 if p is None else p


def make_divisible(value: int, divisor: int = 8) -> int:
    return int((value + divisor // 2) // divisor * divisor)


# ------------------------------------------------------------
# Conv + Norm + Act block
# ------------------------------------------------------------
class ConvModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        k: int,
        s: int = 1,
        p: int = 0,
        dilation: int = 1,
        groups: int = 1,
        norm_cfg: Optional[dict] = None,
        act_cfg: Optional[dict] = None
    ):
        super().__init__()
        layers = [nn.Conv2d(
            in_channels, out_channels, k, s, p,
            dilation=dilation, groups=groups,
            bias=(norm_cfg is None)
        )]

        if norm_cfg:
            layers.append(self._build_norm(out_channels, norm_cfg))
        if act_cfg:
            layers.append(self._build_act(act_cfg))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)

    def _build_norm(self, nf, cfg):
        if cfg["type"] == "BN":
            return nn.BatchNorm2d(nf, momentum=cfg.get("momentum", 0.1), eps=cfg.get("eps", 1e-5))
        raise NotImplementedError

    def _build_act(self, cfg):
        if cfg["type"] == "ReLU":
            return nn.ReLU(inplace=True)
        if cfg["type"] == "SiLU":
            return nn.SiLU(inplace=True)
        raise NotImplementedError


# ------------------------------------------------------------
# Multi-Scale Feature Enhancement Module (MSFEM)
# ------------------------------------------------------------
class MSFEM(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        kernel_sizes: Sequence[int] = (3, 5, 7, 9, 11),
        dilations: Sequence[int] = (1, 1, 1, 1, 1),
        expansion: float = 1.0,
        norm_cfg: Optional[dict] = dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg: Optional[dict] = dict(type='SiLU')
    ):
        super().__init__()

        out_channels = out_channels or in_channels
        hidden = make_divisible(int(out_channels * expansion), 8)

        self.pre_conv = ConvModule(in_channels, hidden, 1, norm_cfg=norm_cfg, act_cfg=act_cfg)

        self.dw = nn.ModuleList([
            ConvModule(
                hidden, hidden, k,
                p=autopad(k, None, d), dilation=d,
                groups=hidden, norm_cfg=None, act_cfg=None
            )
            for k, d in zip(kernel_sizes, dilations)
        ])

        self.pw_conv = ConvModule(hidden, hidden, 1, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.post_conv = ConvModule(hidden, out_channels, 1, norm_cfg=norm_cfg, act_cfg=act_cfg)

    def forward(self, x):
        x = self.pre_conv(x)
        x_dw = sum(dw(x) for dw in self.dw) + x
        x = self.pw_conv(x_dw)
        return self.post_conv(x)


# ------------------------------------------------------------
# ResNet wrappers
# ------------------------------------------------------------
class RB(nn.Module):
    def __init__(self, dim_in, dim_out, time_dim, resnet_block_groups=8):
        super().__init__()
        self.rb = ResnetBlock(dim_in, dim_out, time_emb_dim=time_dim, groups=resnet_block_groups)

    def forward(self, x, t):
        return self.rb(x, t)


class EM(nn.Module):
    """Encoder Module"""
    def __init__(self, dim_x, dim_g, time_x, time_g, resnet_block_groups=8):
        super().__init__()
        self.rb_x1 = RB(dim_x, dim_x, time_x, resnet_block_groups)
        self.rb_g1 = RB(dim_g, dim_g, time_g, resnet_block_groups)
        self.hfcam = HFCAM(dim_x, dim_g, num_heads=8)

    def forward(self, x, g, t_x, t_g):
        x = self.rb_x1(x, t_x)
        g = self.rb_g1(g, t_g)

        x = self.hfcam(x, g)
        return (x, g), x.clone()


class DM(nn.Module):
    """Decoder Module"""
    def __init__(self, dim_in, dim_out, time_dim, resnet_block_groups=8):
        super().__init__()
        self.rb = RB(dim_in, dim_out, time_dim, resnet_block_groups)

    def forward(self, x, h, t):
        x = torch.cat((x, h), dim=1)
        return self.rb(x, t)


# ------------------------------------------------------------
# HFGSegdiff Main Model
# ------------------------------------------------------------
class HFGSegdiff(nn.Module):
    def __init__(
        self,
        dim_x, dim_g,
        channels_x=1, channels_g=3,
        init_dim=None, out_dim=None,
        dim_mults=(1, 2, 4, 8),
        dim_x_mults=None, dim_g_mults=None,
        resnet_block_groups=4,
        **kwargs
    ):
        super().__init__()

        # initial dims
        init_dim_x = default(init_dim, dim_x)
        init_dim_g = default(init_dim, dim_g)

        dims_x = [init_dim_x, *map(lambda m: dim_x * m, default(dim_x_mults, dim_mults))]
        dims_g = [init_dim_g, *map(lambda m: dim_g * m, default(dim_g_mults, dim_mults))]

        in_out_x = list(zip(dims_x[:-1], dims_x[1:]))
        in_out_g = list(zip(dims_g[:-1], dims_g[1:]))
        num_res = len(in_out_x)

        # time embedding mlps
        time_dim_x = dim_x * 4
        self.time_mlp_x = nn.Sequential(
            SinusoidalPositionEmbeddings(dim_x),
            nn.Linear(dim_x, time_dim_x),
            nn.GELU(),
            nn.Linear(time_dim_x, time_dim_x),
        )

        time_dim_g = dim_g * 4
        self.time_mlp_g = nn.Sequential(
            SinusoidalPositionEmbeddings(dim_g),
            nn.Linear(dim_g, time_dim_g),
            nn.GELU(),
            nn.Linear(time_dim_g, time_dim_g),
        )

        # initial projections
        self.init_conv_x = nn.Conv2d(channels_x, init_dim_x, 1)
        self.init_conv_g = nn.Conv2d(channels_g, init_dim_g, 1)

        # Encoder
        self.encoder_blocks = nn.ModuleList([])
        for i, ((dx_in, dx_out), (dg_in, dg_out)) in enumerate(zip(in_out_x, in_out_g)):
            is_last = i >= (num_res - 1)

            encoder = EM(dx_in, dg_in, time_dim_x, time_dim_g, resnet_block_groups)
            g_down = nn.Conv2d(dg_in, dg_out, 3, padding=1) if is_last else Downsample(dg_in, dg_out)
            x_down = nn.Conv2d(dx_in, dx_out, 3, padding=1) if is_last else Downsample(dx_in, dx_out)

            self.encoder_blocks.append(nn.ModuleList([encoder, g_down, x_down]))

        # Bottleneck
        self.rb_before = RB(dims_x[-1] + dims_g[-1], dims_x[-1], time_dim_x, resnet_block_groups)
        self.msfem = MSFEM(dims_x[-1], dims_x[-1])

        # Decoder
        self.decoder_blocks = nn.ModuleList([])
        for i, (dx_in, dx_out) in enumerate(reversed(in_out_x)):
            is_last = i == (len(in_out_x) - 1)

            decoder = DM(dx_in + dx_out, dx_out, time_dim_x, resnet_block_groups)
            d_up = nn.Conv2d(dx_out, dx_in, 3, padding=1) if is_last else Upsample(dx_out, dx_in)

            self.decoder_blocks.append(nn.ModuleList([decoder, d_up]))

        # Final fusion
        self.final_rb = RB(2 * dim_x + dim_g, dim_x, time_dim_x, resnet_block_groups=1)
        self.final_conv = nn.Conv2d(dim_x, default(out_dim, channels_x), 1)

    # --------------------------------------------------------
    def forward(self, x, g, time):
        x = self.init_conv_x(x)
        r_x = x.clone()

        g = self.init_conv_g(g)
        r_g = g.clone()

        t_x = self.time_mlp_x(time)
        t_g = self.time_mlp_g(time)

        skips = []
        for encoder, g_down, x_down in self.encoder_blocks:
            (x, g), h = encoder(x, g, t_x, t_g)
            skips.append(h)
            g = g_down(g)
            x = x_down(x)

        x = self.rb_before(torch.cat((x, g), dim=1), t_x)

        x1 = self.msfem(x)
        x = x1 * x + x1

        for decoder, d_up in self.decoder_blocks:
            h = skips.pop()
            x = decoder(x, h, t_x)
            x = d_up(x)

        x = self.final_rb(torch.cat((x, r_x, r_g), dim=1), t_x)
        return self.final_conv(x)
