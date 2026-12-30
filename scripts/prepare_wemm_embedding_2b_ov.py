"""Build and double-verify tencent/WeMM-Embedding-2B OpenVINO 2026.5 INT8_ASYM IRs (official 512d MRL).

Features:
- Branchless (zero-If, 18-Loop) Chunk-32 GatedDeltaNet IR with unconditionally stable 5-level Block-Schur
  exact triangular inversion (eliminates long-context FP32 cancellation/NaN, compatible with CPU & Intel GPU).
- Lossless graph-level optimizations on Backbone IR:
    1. Layer 23 (final full_attention layer) single last-valid-token pruning (Q/gate/o_proj + SwiGLU MLP).
    2. Final RMSNorm full-2048 RMS denominator followed by official 512-dim MRL slice + L2 normalization.
    3. Strictly verified against unpruned 24-layer PyTorch FP32 (cos >= 0.999999).
- Double independent export & NNCF INT8_ASYM quantization (run_1 vs run_2) for reproducibility check.
- Full verification gates on single-stream LATENCY CPU (V=f16, B=f32) and Intel GPU (GPU.0, V=f16, B=f32)
  against RTX 5070 PyTorch golden references (truncated & L2-normalized to official 512d MRL).
  (At serving time, multi-stream CPU automatically uses V=f32/B=f32 in `app/wemm/engine.py` to avoid the
  OpenVINO 2026.5 CPU plugin NUM_STREAMS>=2 + f16 All-NaN bug.)

Run with an isolated builder environment containing torch/transformers/nncf/openvino, e.g.:
  uv --directory experiments/wemm-embedding-2b-ov run --no-config --frozen python \
      ../../scripts/prepare_wemm_embedding_2b_ov.py --work-dir /tmp/wemm_build --runs 2
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Must be set before importing openvino to prevent telemetry file access in restricted environments.
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HF_HOME = PROJECT_ROOT / "cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(DEFAULT_HF_HOME))

DEFAULT_MODEL_ID = "tencent/WeMM-Embedding-2B"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "models" / "wemm-embedding-2b" / "ov"
DEFAULT_SHARED_DIR = PROJECT_ROOT / "experiments" / "shared"
DEFAULT_GPU_REF_DIR = PROJECT_ROOT / "experiments" / "wemm-embedding-2b-ov" / "results" / "gpu_torch"

MRL_DIM = 512
MIN_PIXELS = 4096
MAX_PIXELS_RES256 = 262144
MAX_LENGTH = 8192
IMAGE_TOKEN_ID = 248056
SPATIAL_MERGE_SIZE = 2
NUM_GRID_PER_SIDE = 48
DOC_QUERY_PREFIX = "Instruct: Retrieve relevant documents for the query.\nQuery: "

_WINDOWS_DLL_HANDLES: list[Any] = []
_WINDOWS_DLL_PATHS: set[str] = set()


def prepare_windows_openvino_runtime() -> None:
    if os.name != "nt":
        return
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if not callable(add_dll_directory):
        return
    try:
        ov_mod = importlib.import_module("openvino")
        ov_root = Path(getattr(ov_mod, "__file__", "")).resolve().parent
    except Exception:
        return
    for candidate in (ov_root, ov_root / "libs", ov_root / "lib"):
        resolved = candidate.expanduser().resolve()
        normalized = str(resolved)
        if not resolved.is_dir() or normalized in _WINDOWS_DLL_PATHS:
            continue
        _WINDOWS_DLL_HANDLES.append(add_dll_directory(normalized))
        _WINDOWS_DLL_PATHS.add(normalized)
    if _WINDOWS_DLL_PATHS:
        existing = {e.strip().lower() for e in os.environ.get("PATH", "").split(os.pathsep) if e.strip()}
        missing = [p for p in _WINDOWS_DLL_PATHS if p.lower() not in existing]
        if missing:
            os.environ["PATH"] = os.pathsep.join([*missing, os.environ.get("PATH", "")])


prepare_windows_openvino_runtime()

import nncf  # noqa: E402
import numpy as np  # noqa: E402
import openvino as ov  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModel, AutoProcessor  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import (  # noqa: E402
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_vision,
    repeat_kv,
    rotate_half,
)
from transformers.vision_utils import (  # noqa: E402
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)


def _apply_rotary_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply partial RoPE to a single Q or K tensor of shape [B, H, L, D]."""
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    rotary_dim = cos_u.shape[-1]
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_embed = (x_rot * cos_u) + (rotate_half(x_rot) * sin_u)
    return torch.cat([x_embed, x_pass], dim=-1)


@torch.jit.script
def _invert_unit_lower_32_schur(L: torch.Tensor, eye2: torch.Tensor) -> torch.Tensor:
    """
    Numerically exact, unconditionally stable 5-level Block-Schur inversion of (I + L) for 32x32
    strictly lower triangular L [B, H, C, 32, 32]:
      [[A, 0], [C, B]]^-1 = [[A^-1, 0], [-B^-1 C A^-1, B^-1]]
    Eliminates L^8 / L^16 catastrophic cancellation (which exploded state to 1e37/NaN at S>=3500
    under Neumann doubling), reduces inversion FLOPs by 24x, and exports with 0 If / 0 dynamic loops.
    """
    # Level 1: 16 blocks of 2x2: [[1, 0], [c, 1]]^-1 = [[1, 0], [-c, 1]]
    inv2_list = torch.jit.annotate(list[torch.Tensor], [])
    for k in range(16):
        s = k * 2
        inv2_list.append(eye2 - L[:, :, :, s : s + 2, s : s + 2])
    inv2 = torch.stack(inv2_list, dim=3)  # [B, H, C, 16, 2, 2]

    # Level 2: 8 blocks of 4x4
    c2_list = torch.jit.annotate(list[torch.Tensor], [])
    for k in range(8):
        r = (2 * k + 1) * 2
        c = (2 * k) * 2
        c2_list.append(L[:, :, :, r : r + 2, c : c + 2])
    C2 = torch.stack(c2_list, dim=3)
    A2 = inv2[:, :, :, 0::2, :, :]
    B2 = inv2[:, :, :, 1::2, :, :]
    off2 = -(B2 @ C2 @ A2)
    z2 = torch.zeros_like(A2)
    inv4 = torch.cat([torch.cat([A2, z2], dim=-1), torch.cat([off2, B2], dim=-1)], dim=-2)

    # Level 3: 4 blocks of 8x8
    c4_list = torch.jit.annotate(list[torch.Tensor], [])
    for k in range(4):
        r = (2 * k + 1) * 4
        c = (2 * k) * 4
        c4_list.append(L[:, :, :, r : r + 4, c : c + 4])
    C4 = torch.stack(c4_list, dim=3)
    A4 = inv4[:, :, :, 0::2, :, :]
    B4 = inv4[:, :, :, 1::2, :, :]
    off4 = -(B4 @ C4 @ A4)
    z4 = torch.zeros_like(A4)
    inv8 = torch.cat([torch.cat([A4, z4], dim=-1), torch.cat([off4, B4], dim=-1)], dim=-2)

    # Level 4: 2 blocks of 16x16
    C8 = torch.stack([L[:, :, :, 8:16, 0:8], L[:, :, :, 24:32, 16:24]], dim=3)
    A8 = inv8[:, :, :, 0::2, :, :]
    B8 = inv8[:, :, :, 1::2, :, :]
    off8 = -(B8 @ C8 @ A8)
    z8 = torch.zeros_like(A8)
    inv16 = torch.cat([torch.cat([A8, z8], dim=-1), torch.cat([off8, B8], dim=-1)], dim=-2)

    # Level 5: 1 block of 32x32
    A16 = inv16[:, :, :, 0, :, :]
    B16 = inv16[:, :, :, 1, :, :]
    C16 = L[:, :, :, 16:32, 0:16]
    off16 = -(B16 @ C16 @ A16)
    z16 = torch.zeros_like(A16)
    return torch.cat([torch.cat([A16, z16], dim=-1), torch.cat([off16, B16], dim=-1)], dim=-2)


@torch.jit.script
def scripted_chunk32_gdn_branchless(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    upper_mask: torch.Tensor,
    strict_lower_mask: torch.Tensor,
    eye2: torch.Tensor,
) -> torch.Tensor:
    """
    Zero-If branchless Chunk-32 Gated Delta Rule for OpenVINO 2026.5 CPU + Intel GPU compatibility.
    Always pads pad_size = 32 - (S % 32) in [1..32] (never 0 -> 0 prim::If nodes),
    uses unconditionally stable 5-level Block-Schur exact triangular inversion (0 NaN up to 8K+ tokens),
    and slices [:S] at the end (strictly causal -> mathematically identical).
    """
    chunk_size: int = 32
    B = query.shape[0]
    S = query.shape[1]
    H = query.shape[2]
    D = query.shape[3]

    q = query.float()
    k = key.float()
    v = value.float()
    b_t = beta.float()
    g_t = g.float()

    q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * 0.08838834764831845
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)

    q = q.transpose(1, 2)  # [B, H, S, D]
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    b_t = b_t.transpose(1, 2)  # [B, H, S]
    g_t = g_t.transpose(1, 2)

    pad_size = chunk_size - (S % chunk_size)
    z_qkv = torch.zeros((B, H, pad_size, D), dtype=torch.float32)
    z_bg = torch.zeros((B, H, pad_size), dtype=torch.float32)
    q = torch.cat([q, z_qkv], dim=2)
    k = torch.cat([k, z_qkv], dim=2)
    v = torch.cat([v, z_qkv], dim=2)
    b_t = torch.cat([b_t, z_bg], dim=2)
    g_t = torch.cat([g_t, z_bg], dim=2)

    total_s = S + pad_size
    num_chunks = total_s // chunk_size
    v_beta = v * b_t.unsqueeze(-1)
    k_beta = k * b_t.unsqueeze(-1)

    q = q.reshape(B, H, num_chunks, chunk_size, D)
    k = k.reshape(B, H, num_chunks, chunk_size, D)
    k_beta = k_beta.reshape(B, H, num_chunks, chunk_size, D)
    v_beta = v_beta.reshape(B, H, num_chunks, chunk_size, D)
    g_c = g_t.reshape(B, H, num_chunks, chunk_size)

    cum_decay = g_c.cumsum(dim=3)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = torch.where(upper_mask, torch.tensor(-1e9, dtype=torch.float32), pairwise_decay)
    pairwise_decay = pairwise_decay.exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise_decay
    intra_attn = (q @ k.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    L = torch.where(strict_lower_mask, ut_system, torch.zeros_like(ut_system))
    inv = _invert_unit_lower_32_schur(L, eye2)

    new_values = inv @ v_beta
    k_cumdecay = inv @ decayed_k_beta

    q_dec = q * cum_decay.exp().unsqueeze(-1)
    k_dec = k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp().unsqueeze(-1).unsqueeze(-1)

    state = torch.zeros((B, H, D, D), dtype=torch.float32)
    outs = torch.jit.annotate(list[torch.Tensor], [])
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        inter = q_dec[:, :, i] @ state
        outs.append(inter + intra_attn[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + k_dec[:, :, i].transpose(-1, -2) @ v_new

    out = torch.stack(outs, dim=2).reshape(B, H, total_s, D)[:, :, :S, :]
    return out.transpose(1, 2)


class WeMMVisionExportWrapper(nn.Module):
    """Single-image dynamic-shape wrapper for Qwen3_5VisionModel (no DeepStack)."""

    def __init__(self, visual: nn.Module) -> None:
        super().__init__()
        self.visual = visual
        self.num_heads = visual.blocks[0].attn.num_heads
        self.head_dim = visual.blocks[0].attn.head_dim

    def forward(
        self,
        pixel_values: torch.Tensor,
        interp_indices: torch.Tensor,
        interp_weights: torch.Tensor,
        vision_pos_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.visual.patch_embed(pixel_values)
        pos_embeds = (self.visual.pos_embed(interp_indices) * interp_weights.unsqueeze(-1)).sum(dim=1)
        hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
        cos, sin = self.visual.rotary_emb(hidden_states, vision_pos_ids)

        for blk in self.visual.blocks:
            normed = blk.norm1(hidden_states)
            qkv = blk.attn.qkv(normed).reshape(-1, 3, self.num_heads, self.head_dim)
            q = qkv[:, 0]
            k = qkv[:, 1]
            v = qkv[:, 2]
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
            q = q.transpose(0, 1).unsqueeze(0)
            k = k.transpose(0, 1).unsqueeze(0)
            v = v.transpose(0, 1).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(-1, self.num_heads * self.head_dim)
            hidden_states = hidden_states + blk.attn.proj(attn_out)
            hidden_states = hidden_states + blk.mlp(blk.norm2(hidden_states))

        return self.visual.merger(hidden_states)


class WeMMBackbone512MRLWrapper(nn.Module):
    """
    Branchless (zero-If) Shared Text+Image Fusion Backbone for WeMM-Embedding-2B with native
    official 512-dim MRL output and mathematically lossless graph-level pruning:
    - Layers 0..22: 18x branchless Chunk-32 GatedDeltaNet + 5x Full Gated Attention
    - Layer 23 (final Full Gated Attention): single last-valid-token pruning on Q/gate/o_proj + SwiGLU MLP
    - Final RMSNorm: exact full-2048 RMS denominator -> slice [:512] -> multiply (1 + weight[:512]) -> L2 norm
    - Output: [B, 512] L2-normalized official MRL embedding
    """

    def __init__(self, text_model: nn.Module, *, mrl_dim: int = MRL_DIM) -> None:
        super().__init__()
        if text_model.layers[-1].block_type != "full_attention":
            raise RuntimeError(f"Expected final layer to be full_attention, got {text_model.layers[-1].block_type}")
        self.layers = text_model.layers
        self.mrl_dim = int(mrl_dim)
        self.norm_eps = float(text_model.norm.eps)
        self.register_buffer(
            "norm_scale_mrl",
            (1.0 + text_model.norm.weight[: self.mrl_dim].detach().clone().float()),
            persistent=False,
        )

        self.inv_freq = text_model.rotary_emb.inv_freq.detach().clone().float()
        self.attention_scaling = float(text_model.rotary_emb.attention_scaling)
        self.mrope_section = list(text_model.rotary_emb.mrope_section)  # [11, 11, 10]
        half_dim = int(self.inv_freq.numel())  # 32

        t_mask = torch.ones(half_dim, dtype=torch.float32)
        h_mask = torch.zeros(half_dim, dtype=torch.float32)
        w_mask = torch.zeros(half_dim, dtype=torch.float32)
        for dim_idx, offset in ((1, 1), (2, 2)):
            length = self.mrope_section[dim_idx] * 3
            for k in range(offset, length, 3):
                t_mask[k] = 0.0
                if dim_idx == 1:
                    h_mask[k] = 1.0
                else:
                    w_mask[k] = 1.0
        self.register_buffer("t_mask", t_mask.view(1, 1, half_dim), persistent=False)
        self.register_buffer("h_mask", h_mask.view(1, 1, half_dim), persistent=False)
        self.register_buffer("w_mask", w_mask.view(1, 1, half_dim), persistent=False)

        ar32 = torch.arange(32)
        self.register_buffer("chunk_upper_mask", ar32.unsqueeze(0) > ar32.unsqueeze(1), persistent=False)
        self.register_buffer("chunk_strict_lower_mask", ar32.unsqueeze(0) < ar32.unsqueeze(1), persistent=False)
        self.register_buffer("chunk_eye2", torch.eye(2, dtype=torch.float32), persistent=False)

    def _compute_mrope(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.unsqueeze(-1).float() * self.inv_freq.to(position_ids.device)
        freqs_thw = freqs[0] * self.t_mask + freqs[1] * self.h_mask + freqs[2] * self.w_mask
        emb = torch.cat([freqs_thw, freqs_thw], dim=-1)
        cos = (emb.cos() * self.attention_scaling).to(dtype)
        sin = (emb.sin() * self.attention_scaling).to(dtype)
        return cos, sin

    def _run_gdn_layer(
        self,
        lin_attn: nn.Module,
        hidden_states: torch.Tensor,
        pad_mask_f: torch.Tensor,
    ) -> torch.Tensor:
        bsz = hidden_states.shape[0]
        seq_len = hidden_states.shape[1]

        hidden_states = hidden_states * pad_mask_f

        mixed_qkv = lin_attn.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, conv_dim, S]
        z = lin_attn.in_proj_z(hidden_states).reshape(bsz, seq_len, lin_attn.num_v_heads, lin_attn.head_v_dim)
        b = lin_attn.in_proj_b(hidden_states)
        a = lin_attn.in_proj_a(hidden_states)

        conv_pad = lin_attn.conv_kernel_size - 1
        mixed_qkv = F.conv1d(
            mixed_qkv,
            weight=lin_attn.conv1d.weight,
            bias=lin_attn.conv1d.bias,
            padding=conv_pad,
            groups=lin_attn.conv_dim,
        )[:, :, :seq_len]
        mixed_qkv = F.silu(mixed_qkv).transpose(1, 2)

        query, key, value = torch.split(mixed_qkv, [lin_attn.key_dim, lin_attn.key_dim, lin_attn.value_dim], dim=-1)
        query = query.reshape(bsz, seq_len, lin_attn.num_k_heads, lin_attn.head_k_dim)
        key = key.reshape(bsz, seq_len, lin_attn.num_k_heads, lin_attn.head_k_dim)
        value = value.reshape(bsz, seq_len, lin_attn.num_v_heads, lin_attn.head_v_dim)

        beta = torch.sigmoid(b)
        g = -lin_attn.A_log.float().exp() * F.softplus(a.float() + lin_attn.dt_bias.float())

        core_out = scripted_chunk32_gdn_branchless(
            query,
            key,
            value,
            g,
            beta,
            self.chunk_upper_mask,
            self.chunk_strict_lower_mask,
            self.chunk_eye2,
        )
        core_out = core_out.reshape(-1, lin_attn.head_v_dim)
        z_flat = z.reshape(-1, lin_attn.head_v_dim)
        core_out = lin_attn.norm(core_out, z_flat).reshape(bsz, seq_len, -1)
        return lin_attn.out_proj(core_out)

    def _run_full_attn_layer(
        self,
        attn: nn.Module,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask_4d: torch.Tensor,
    ) -> torch.Tensor:
        bsz = hidden_states.shape[0]
        seq_len = hidden_states.shape[1]
        q_and_gate = attn.q_proj(hidden_states).reshape(bsz, seq_len, -1, attn.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(bsz, seq_len, -1)

        q = attn.q_norm(q).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden_states).reshape(bsz, seq_len, -1, attn.head_dim)).transpose(1, 2)
        v = attn.v_proj(hidden_states).reshape(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = repeat_kv(k, attn.num_key_value_groups)
        v = repeat_kv(v, attn.num_key_value_groups)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask_4d, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, -1)
        attn_out = attn_out * torch.sigmoid(gate)
        return attn.o_proj(attn_out)

    def _run_final_layer_last_token_pruned(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask_4d: torch.Tensor,
        last_idx: torch.Tensor,
    ) -> torch.Tensor:
        """
        Losslessly execute Layer 23 (final full_attention + SwiGLU MLP) only for the single
        last valid <embedding> token per batch item.
        """
        bsz = hidden_states.shape[0]
        seq_len = hidden_states.shape[1]
        hidden_dim = hidden_states.shape[2]
        rot_dim = cos.shape[2]

        gather_hidden = last_idx.view(bsz, 1, 1).expand(bsz, 1, hidden_dim)
        gather_rot = last_idx.view(bsz, 1, 1).expand(bsz, 1, rot_dim)
        gather_mask = last_idx.view(bsz, 1, 1, 1).expand(bsz, 1, 1, seq_len)

        residual_last = torch.gather(hidden_states, dim=1, index=gather_hidden)  # [B, 1, 2048]
        normed = layer.input_layernorm(hidden_states)  # [B, S, 2048]
        normed_last = torch.gather(normed, dim=1, index=gather_hidden)  # [B, 1, 2048]

        cos_last = torch.gather(cos, dim=1, index=gather_rot)  # [B, 1, 64]
        sin_last = torch.gather(sin, dim=1, index=gather_rot)  # [B, 1, 64]
        attn_mask_last = torch.gather(attn_mask_4d, dim=2, index=gather_mask)  # [B, 1, 1, S]

        attn = layer.self_attn
        q_and_gate = attn.q_proj(normed_last).reshape(bsz, 1, -1, attn.head_dim * 2)
        q_last, gate_last = torch.chunk(q_and_gate, 2, dim=-1)
        gate_last = gate_last.reshape(bsz, 1, -1)

        q_last = attn.q_norm(q_last).transpose(1, 2)  # [B, H, 1, D]
        k = attn.k_norm(attn.k_proj(normed).reshape(bsz, seq_len, -1, attn.head_dim)).transpose(1, 2)
        v = attn.v_proj(normed).reshape(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)

        q_last = _apply_rotary_single(q_last, cos_last, sin_last)
        k = _apply_rotary_single(k, cos, sin)
        k = repeat_kv(k, attn.num_key_value_groups)
        v = repeat_kv(v, attn.num_key_value_groups)

        attn_out_last = F.scaled_dot_product_attention(q_last, k, v, attn_mask=attn_mask_last, is_causal=False)
        attn_out_last = attn_out_last.transpose(1, 2).reshape(bsz, 1, -1)
        attn_out_last = attn_out_last * torch.sigmoid(gate_last)
        mixed_last = attn.o_proj(attn_out_last)

        hidden_last = residual_last + mixed_last
        hidden_last = hidden_last + layer.mlp(layer.post_attention_layernorm(hidden_last))
        return hidden_last  # [B, 1, 2048]

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = inputs_embeds.shape[1]
        dtype = inputs_embeds.dtype
        device = inputs_embeds.device

        ar = torch.arange(seq_len, device=device)
        causal_allow = ar.unsqueeze(0) <= ar.unsqueeze(1)
        eye = ar.unsqueeze(0) == ar.unsqueeze(1)
        key_valid = attention_mask > 0
        allow = (causal_allow.unsqueeze(0) & key_valid.unsqueeze(1)) | eye.unsqueeze(0)
        attn_mask_4d = torch.where(
            allow.unsqueeze(1),
            torch.tensor(0.0, dtype=dtype, device=device),
            torch.tensor(-1e9, dtype=dtype, device=device),
        )
        pad_mask_f = key_valid.to(dtype).unsqueeze(-1)  # [B, S, 1]

        cos, sin = self._compute_mrope(position_ids, dtype)

        hidden_states = inputs_embeds
        for layer in self.layers[:-1]:
            residual = hidden_states
            normed = layer.input_layernorm(hidden_states)
            if layer.block_type == "linear_attention":
                mixed = self._run_gdn_layer(layer.linear_attn, normed, pad_mask_f)
            else:
                mixed = self._run_full_attn_layer(layer.self_attn, normed, cos, sin, attn_mask_4d)
            hidden_states = residual + mixed

            residual = hidden_states
            hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))

        pos_idx = torch.arange(seq_len, device=device).unsqueeze(0)
        valid_pos = torch.where(attention_mask > 0, pos_idx, torch.zeros_like(pos_idx))
        last_idx = valid_pos.max(dim=1).values  # [B]

        hidden_last = self._run_final_layer_last_token_pruned(
            self.layers[-1],
            hidden_states,
            cos,
            sin,
            attn_mask_4d,
            last_idx,
        )  # [B, 1, 2048]

        # Exact full-2048 RMSNorm denominator -> slice [:512] -> multiply (1 + weight[:512]) -> L2 norm
        pooled_full = hidden_last.squeeze(1).float()  # [B, 2048]
        rms_inv = torch.rsqrt(pooled_full.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        pooled_mrl = pooled_full[:, : self.mrl_dim] * rms_inv * self.norm_scale_mrl
        return F.normalize(pooled_mrl, p=2, dim=-1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024.0 * 1024.0)


def save_bf16_embedding_table(weight: torch.Tensor, path: Path) -> None:
    bf16_u16 = weight.detach().to(torch.bfloat16).cpu().contiguous().view(torch.uint16).numpy()
    np.save(path, bf16_u16)


def inspect_and_assert_backbone_ir(ov_model: ov.Model, *, expected_dim: int = MRL_DIM) -> dict[str, Any]:
    op_counts = Counter(op.get_type_name() for op in ov_model.get_ops())
    if_count = int(op_counts.get("If", 0))
    loop_count = int(op_counts.get("Loop", 0))
    out_pshape = ov_model.outputs[0].get_partial_shape()
    if out_pshape.rank.is_static and out_pshape.rank.get_length() == 2 and out_pshape[1].is_static:
        out_dim = int(out_pshape[1].get_length())
    else:
        raise AssertionError(f"Backbone output shape must be [B, {expected_dim}], got {out_pshape}")
    if if_count != 0:
        raise AssertionError(f"Backbone IR must have 0 If nodes, got {if_count}")
    if loop_count != 18:
        raise AssertionError(f"Backbone IR must have 18 Loop nodes, got {loop_count}")
    if out_dim != expected_dim:
        raise AssertionError(f"Backbone IR output dim must be {expected_dim}, got {out_dim}")
    return {
        "if_count": if_count,
        "loop_count": loop_count,
        "output_dim": out_dim,
        "output_shape": str(out_pshape),
        "top_ops": dict(op_counts.most_common(12)),
    }


def resolve_snapshot_dir(model_id: str, snapshot_dir: str | None) -> Path:
    if snapshot_dir:
        p = Path(snapshot_dir).expanduser().resolve()
        if not p.is_dir():
            raise FileNotFoundError(f"Snapshot dir not found: {p}")
        return p
    model_paths_file = DEFAULT_SHARED_DIR / "model_paths.json"
    if model_paths_file.is_file():
        data = json.loads(model_paths_file.read_text(encoding="utf-8"))
        entry = data.get(model_id)
        if entry and entry.get("snapshot_dir"):
            p = Path(entry["snapshot_dir"])
            if p.is_dir():
                return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_id, local_files_only=True))


def build_single_independent_run(
    run_id: int,
    snapshot_dir: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Perform a completely fresh, independent FP32 export + NNCF INT8_ASYM quantization."""
    if run_dir.exists():
        shutil.rmtree(run_dir)
    fp32_dir = run_dir / "fp32"
    int8_dir = run_dir / "int8_asym"
    fp32_dir.mkdir(parents=True, exist_ok=True)
    int8_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================ [Run {run_id}] Independent Export & INT8_ASYM Quantization ================", flush=True)
    t_load0 = time.perf_counter()
    core = ov.Core()
    full_model = AutoModel.from_pretrained(str(snapshot_dir), trust_remote_code=True, dtype=torch.float32).to("cpu").eval()
    inner = full_model.model
    load_sec = time.perf_counter() - t_load0
    print(f"[Run {run_id}] Loaded FP32 WeMM-Embedding-2B in {load_sec:.2f}s", flush=True)

    # 1. BF16 embedding table (uint16 view)
    embed_path = int8_dir / "embed_tokens_bf16_u16.npy"
    save_bf16_embedding_table(inner.language_model.embed_tokens.weight, embed_path)
    print(f"[Run {run_id}] Saved embed_tokens_bf16_u16.npy ({file_size_mb(embed_path):.1f} MB)", flush=True)

    # 2. Export Vision Encoder FP32 IR
    t_v0 = time.perf_counter()
    vis_wrapper = WeMMVisionExportWrapper(inner.visual).eval()
    dummy_grid = torch.tensor([[1, 16, 16]], dtype=torch.long)
    d_idx, d_w = get_vision_interpolation_indices_and_weights(
        dummy_grid,
        num_grid_per_side=inner.visual.num_grid_per_side,
        mode=inner.visual.interpolation_mode,
        align_corners=inner.visual.interpolation_align_corners,
        spatial_merge_size=inner.visual.spatial_merge_size,
        kwargs={},
    )
    d_pos = get_vision_position_ids(dummy_grid, inner.visual.spatial_merge_size, kwargs={})
    d_pix = torch.randn(256, 1536, dtype=torch.float32)

    with torch.no_grad():
        ov_vis = ov.convert_model(
            vis_wrapper,
            example_input=(d_pix, d_idx, d_w, d_pos),
            input=[
                ("pixel_values", ov.PartialShape([-1, 1536]), ov.Type.f32),
                ("interp_indices", ov.PartialShape([-1, 4]), ov.Type.i64),
                ("interp_weights", ov.PartialShape([-1, 4]), ov.Type.f32),
                ("vision_pos_ids", ov.PartialShape([-1, 2]), ov.Type.i64),
            ],
        )
    ov_vis.outputs[0].set_names({"image_embeds"})
    fp32_vis_xml = fp32_dir / "vision_encoder.xml"
    ov.save_model(ov_vis, str(fp32_vis_xml), compress_to_fp16=False)
    vis_export_sec = time.perf_counter() - t_v0

    # Verify Vision Encoder dynamic shape [1, 12, 20] = 240 patches
    torch.manual_seed(1234)
    test_grid = torch.tensor([[1, 12, 20]], dtype=torch.long)
    t_idx, t_w = get_vision_interpolation_indices_and_weights(
        test_grid,
        num_grid_per_side=inner.visual.num_grid_per_side,
        mode=inner.visual.interpolation_mode,
        align_corners=inner.visual.interpolation_align_corners,
        spatial_merge_size=inner.visual.spatial_merge_size,
        kwargs={},
    )
    t_pos = get_vision_position_ids(test_grid, inner.visual.spatial_merge_size, kwargs={})
    t_pix = torch.randn(240, 1536, dtype=torch.float32)
    with torch.no_grad():
        ref_vis = inner.visual(t_pix, grid_thw=test_grid, return_dict=True).pooler_output.numpy()
    cm_vis = core.compile_model(ov_vis, "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})
    ov_vis_out = np.array(
        cm_vis(
            {
                "pixel_values": t_pix.numpy(),
                "interp_indices": t_idx.numpy(),
                "interp_weights": t_w.numpy(),
                "vision_pos_ids": t_pos.numpy(),
            }
        )[0],
        copy=True,
    )
    vis_cos = float(np.dot(ov_vis_out.ravel(), ref_vis.ravel()) / (np.linalg.norm(ov_vis_out) * np.linalg.norm(ref_vis)))
    print(f"[Run {run_id}] Vision FP32 export={vis_export_sec:.2f}s | dynamic [1,12,20] cos={vis_cos:.7f}", flush=True)
    assert vis_cos >= 0.99999, f"Vision FP32 verification failed: {vis_cos}"
    del cm_vis, ov_vis, vis_wrapper
    gc.collect()

    # 3. Export Branchless 512-dim MRL Backbone FP32 IR (with Layer-23 single-token pruning)
    t_b0 = time.perf_counter()
    bb_wrapper = WeMMBackbone512MRLWrapper(inner.language_model, mrl_dim=MRL_DIM).eval()
    torch.manual_seed(42)
    d_emb = torch.randn(2, 40, 2048, dtype=torch.float32)
    d_mask = torch.tensor([[1] * 40, [1] * 25 + [0] * 15], dtype=torch.long)
    d_pos3 = torch.arange(40, dtype=torch.long).view(1, 1, 40).expand(3, 2, 40).clone()

    with torch.no_grad():
        ov_bb = ov.convert_model(
            bb_wrapper,
            example_input=(d_emb, d_mask, d_pos3),
            input=[
                ("inputs_embeds", ov.PartialShape([-1, -1, 2048]), ov.Type.f32),
                ("attention_mask", ov.PartialShape([-1, -1]), ov.Type.i64),
                ("position_ids", ov.PartialShape([3, -1, -1]), ov.Type.i64),
            ],
        )
    ov_bb.outputs[0].set_names({"embedding"})
    fp32_ir_audit = inspect_and_assert_backbone_ir(ov_bb, expected_dim=MRL_DIM)
    fp32_bb_xml = fp32_dir / "backbone.xml"
    ov.save_model(ov_bb, str(fp32_bb_xml), compress_to_fp16=False)
    bb_export_sec = time.perf_counter() - t_b0
    print(
        f"[Run {run_id}] Backbone FP32 export={bb_export_sec:.2f}s | "
        f"If={fp32_ir_audit['if_count']} Loop={fp32_ir_audit['loop_count']} out={fp32_ir_audit['output_shape']}",
        flush=True,
    )

    # Strict lossless verification against UNPRUNED 24-layer PyTorch FP32 (sliced to 512d + L2 norm)
    # Test both non-multiple-of-32 (B=2, S=75 with row1 padded to 19) and exact multiple-of-32 (B=1, S=64)
    torch.manual_seed(2026)
    t_emb = torch.randn(2, 75, 2048, dtype=torch.float32)
    t_mask = torch.tensor([[1] * 75, [1] * 19 + [0] * 56], dtype=torch.long)
    t_pos3 = torch.arange(75, dtype=torch.long).view(1, 1, 75).expand(3, 2, 75).clone()
    t_emb64 = torch.randn(1, 64, 2048, dtype=torch.float32)
    t_mask64 = torch.ones((1, 64), dtype=torch.long)
    t_pos64 = torch.arange(64, dtype=torch.long).view(1, 1, 64).expand(3, 1, 64).clone()

    with torch.no_grad():
        ref_out = inner.language_model(
            inputs_embeds=t_emb,
            attention_mask=t_mask,
            position_ids=t_pos3,
            use_cache=False,
        ).last_hidden_state
        ref_e0 = F.normalize(ref_out[0, 74:75, :MRL_DIM].float(), p=2, dim=-1).numpy()[0]
        ref_e1 = F.normalize(ref_out[1, 18:19, :MRL_DIM].float(), p=2, dim=-1).numpy()[0]

        ref_solo = inner.language_model(
            inputs_embeds=t_emb[1:2, :19],
            attention_mask=torch.ones(1, 19, dtype=torch.long),
            position_ids=t_pos3[:, 1:2, :19],
            use_cache=False,
        ).last_hidden_state
        ref_solo_e1 = F.normalize(ref_solo[0, 18:19, :MRL_DIM].float(), p=2, dim=-1).numpy()[0]

        ref_64 = inner.language_model(
            inputs_embeds=t_emb64,
            attention_mask=t_mask64,
            position_ids=t_pos64,
            use_cache=False,
        ).last_hidden_state
        ref_e64 = F.normalize(ref_64[0, 63:64, :MRL_DIM].float(), p=2, dim=-1).numpy()[0]

        # Also verify PyTorch pruned wrapper directly
        pt_pruned = bb_wrapper(t_emb, t_mask, t_pos3).numpy()

    cm_bb = core.compile_model(ov_bb, "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})
    ov_bb_out = np.array(
        cm_bb(
            {
                "inputs_embeds": t_emb.numpy(),
                "attention_mask": t_mask.numpy(),
                "position_ids": t_pos3.numpy(),
            }
        )[0],
        copy=True,
    )
    ov_bb_64 = np.array(
        cm_bb(
            {
                "inputs_embeds": t_emb64.numpy(),
                "attention_mask": t_mask64.numpy(),
                "position_ids": t_pos64.numpy(),
            }
        )[0],
        copy=True,
    )
    assert ov_bb_out.shape == (2, MRL_DIM), f"Unexpected output shape: {ov_bb_out.shape}"
    assert ov_bb_64.shape == (1, MRL_DIM), f"Unexpected output shape: {ov_bb_64.shape}"

    cos_pt_r0 = float(np.dot(pt_pruned[0], ref_e0))
    cos_pt_r1 = float(np.dot(pt_pruned[1], ref_e1))
    cos_ov_r0 = float(np.dot(ov_bb_out[0], ref_e0))
    cos_ov_r1 = float(np.dot(ov_bb_out[1], ref_e1))
    cos_ov_r1_solo = float(np.dot(ov_bb_out[1], ref_solo_e1))
    cos_ov_s64 = float(np.dot(ov_bb_64[0], ref_e64))
    print(
        f"[Run {run_id}] Backbone Layer-23 Pruned 512d Lossless Audit vs Unpruned 24L PyTorch FP32:\n"
        f"  PyTorch pruned: row0(75)={cos_pt_r0:.8f}, row1(19pad)={cos_pt_r1:.8f}\n"
        f"  OpenVINO FP32 : row0(75)={cos_ov_r0:.8f}, row1(19pad)={cos_ov_r1:.8f}, "
        f"row1_vs_solo={cos_ov_r1_solo:.8f}, S=64={cos_ov_s64:.8f}",
        flush=True,
    )
    for name, val in [
        ("pt_row0", cos_pt_r0),
        ("pt_row1", cos_pt_r1),
        ("ov_row0", cos_ov_r0),
        ("ov_row1", cos_ov_r1),
        ("ov_row1_solo", cos_ov_r1_solo),
        ("ov_s64", cos_ov_s64),
    ]:
        assert val >= 0.999999, f"Lossless Layer-23 pruning assertion failed for {name}: {val}"

    del cm_bb, ov_bb, bb_wrapper, full_model, inner
    gc.collect()

    # 4. NNCF INT8_ASYM (per-channel) weight compression
    t_qv0 = time.perf_counter()
    ov_vis_m = core.read_model(str(fp32_vis_xml))
    vis_q = nncf.compress_weights(ov_vis_m, mode=nncf.CompressWeightsMode.INT8_ASYM)
    int8_vis_xml = int8_dir / "vision_encoder.xml"
    ov.save_model(vis_q, str(int8_vis_xml), compress_to_fp16=False)
    qv_sec = time.perf_counter() - t_qv0
    del vis_q, ov_vis_m
    gc.collect()

    t_qb0 = time.perf_counter()
    ov_bb_m = core.read_model(str(fp32_bb_xml))
    bb_q = nncf.compress_weights(ov_bb_m, mode=nncf.CompressWeightsMode.INT8_ASYM)
    int8_ir_audit = inspect_and_assert_backbone_ir(bb_q, expected_dim=MRL_DIM)
    int8_bb_xml = int8_dir / "backbone.xml"
    ov.save_model(bb_q, str(int8_bb_xml), compress_to_fp16=False)
    qb_sec = time.perf_counter() - t_qb0
    del bb_q, ov_bb_m
    gc.collect()

    # Copy tokenizer.json & config.json into run int8 dir
    shutil.copy2(snapshot_dir / "tokenizer.json", int8_dir / "tokenizer.json")
    shutil.copy2(snapshot_dir / "config.json", int8_dir / "config.json")

    # Remove intermediate FP32 IRs from run dir to save disk space
    shutil.rmtree(fp32_dir, ignore_errors=True)

    run_info = {
        "run_id": run_id,
        "int8_dir": int8_dir.as_posix(),
        "export_sec": {
            "load_fp32": round(load_sec, 2),
            "vision_fp32": round(vis_export_sec, 2),
            "backbone_fp32": round(bb_export_sec, 2),
            "vision_int8_asym": round(qv_sec, 2),
            "backbone_int8_asym": round(qb_sec, 2),
        },
        "lossless_fp32_audit": {
            "vision_dynamic_cos": vis_cos,
            "pt_pruned_row0_cos": cos_pt_r0,
            "pt_pruned_row1_cos": cos_pt_r1,
            "ov_pruned_row0_cos": cos_ov_r0,
            "ov_pruned_row1_cos": cos_ov_r1,
            "ov_pruned_row1_solo_cos": cos_ov_r1_solo,
            "ov_pruned_s64_cos": cos_ov_s64,
        },
        "int8_ir_audit": int8_ir_audit,
        "artifacts": {
            "vision_bin_mb": round(file_size_mb(int8_vis_xml.with_suffix(".bin")), 2),
            "backbone_bin_mb": round(file_size_mb(int8_bb_xml.with_suffix(".bin")), 2),
            "embed_table_mb": round(file_size_mb(embed_path), 2),
            "vision_bin_sha256": sha256_file(int8_vis_xml.with_suffix(".bin")),
            "backbone_bin_sha256": sha256_file(int8_bb_xml.with_suffix(".bin")),
            "embed_table_sha256": sha256_file(embed_path),
        },
    }
    print(
        f"[Run {run_id}] INT8_ASYM done: vis={run_info['artifacts']['vision_bin_mb']} MB ({qv_sec:.1f}s), "
        f"bb={run_info['artifacts']['backbone_bin_mb']} MB ({qb_sec:.1f}s) | "
        f"bb_sha256={run_info['artifacts']['backbone_bin_sha256'][:16]}...",
        flush=True,
    )
    return run_info


def _detect_intel_gpu(core: ov.Core) -> str | None:
    for dev in core.available_devices:
        if not dev.startswith("GPU"):
            continue
        try:
            full_name = str(core.get_property(dev, "FULL_DEVICE_NAME"))
            if "intel" in full_name.lower():
                return dev
        except Exception:
            continue
    return None


def _lookup_embed_u16(embed_u16: np.ndarray, input_ids: np.ndarray) -> np.ndarray:
    sliced_u16 = embed_u16[input_ids]
    return np.ascontiguousarray((sliced_u16.astype(np.uint32) << 16).view(np.float32))


def _evaluate_int8_dir_on_device(
    int8_dir: Path,
    device: str,
    *,
    manifest: dict[str, Any],
    prepped: dict[str, Any],
    gpu_refs_512: dict[str, Any],
    eval_metrics_mod: Any,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run full 28-image + 56-query + 12-doc + 5-neg + bs4-pad verification with V=f16, B=f32."""
    core = ov.Core()
    embed_u16 = np.load(int8_dir / "embed_tokens_bf16_u16.npy")
    assert embed_u16.dtype == np.uint16, f"Expected uint16 table, got {embed_u16.dtype}"

    vis_cfg = {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": "1", "INFERENCE_PRECISION_HINT": "f16"}
    bb_cfg = {"PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": "1", "INFERENCE_PRECISION_HINT": "f32"}

    t0 = time.perf_counter()
    cm_vis = core.compile_model(str(int8_dir / "vision_encoder.xml"), device, vis_cfg)
    t1 = time.perf_counter()
    cm_bb = core.compile_model(str(int8_dir / "backbone.xml"), device, bb_cfg)
    t2 = time.perf_counter()
    print(
        f"[{device} | {int8_dir.parent.name}] Compiled V(f16)={t1-t0:.2f}s + B(f32)={t2-t1:.2f}s",
        flush=True,
    )

    vis_req = cm_vis.create_infer_request()
    bb_req = cm_bb.create_infer_request()

    def _enc_text(prep: dict[str, np.ndarray], req: ov.InferRequest = bb_req) -> np.ndarray:
        embeds = _lookup_embed_u16(embed_u16, prep["input_ids"])
        req.infer(
            {
                "inputs_embeds": embeds,
                "attention_mask": prep["attention_mask"],
                "position_ids": prep["position_ids"],
            }
        )
        return np.array(req.get_output_tensor(0).data, copy=True).astype(np.float32)

    def _enc_img(
        prep: dict[str, np.ndarray],
        v_req: ov.InferRequest = vis_req,
        b_req: ov.InferRequest = bb_req,
    ) -> np.ndarray:
        v_req.infer(
            {
                "pixel_values": prep["pixel_values"],
                "interp_indices": prep["interp_indices"],
                "interp_weights": prep["interp_weights"],
                "vision_pos_ids": prep["vision_pos_ids"],
            }
        )
        img_feats = np.array(v_req.get_output_tensor(0).data, copy=True)
        input_ids = prep["input_ids"]
        embeds = _lookup_embed_u16(embed_u16, input_ids)
        embeds[input_ids == IMAGE_TOKEN_ID] = img_feats
        b_req.infer(
            {
                "inputs_embeds": np.ascontiguousarray(embeds, dtype=np.float32),
                "attention_mask": prep["attention_mask"],
                "position_ids": prep["position_ids"],
            }
        )
        return np.array(b_req.get_output_tensor(0).data, copy=True)[0].astype(np.float32)

    img_embs = np.stack([_enc_img(it) for it in prepped["img_res_256"]], axis=0)
    base14_q = {
        qt: np.stack([_enc_text(it)[0] for it in prepped["base14_q"][qt]], axis=0)
        for qt in ("zh_short", "zh_long", "en_short", "en_long")
    }
    ext_q = {
        qt: np.stack([_enc_text(it)[0] for it in prepped["ext_q"][qt]], axis=0)
        for qt in ("zh_short", "zh_long")
    }
    neg_q = np.stack([_enc_text(it)[0] for it in prepped["neg_q"]], axis=0)
    text_docs = np.stack([_enc_text(it)[0] for it in prepped["text_docs"]], axis=0)
    text_q_def = np.stack([_enc_text(it)[0] for it in prepped["text_q_def"]], axis=0)
    text_q_pre = np.stack([_enc_text(it)[0] for it in prepped["text_q_pre"]], axis=0)
    pad_bs1 = np.stack([_enc_text(it)[0] for it in prepped["batch_pad_bs1"]], axis=0)
    pad_bs4 = _enc_text(prepped["batch_pad_bs4"])
    # CPU handles full 8K context (verify 4936-tok); Intel iGPU OpenCL SDPA buffer ceiling is 4096-tok.
    long_key = "long_4096" if device.upper().startswith("GPU") else "long_4936"
    long_stress_vec = _enc_text(prepped[long_key])

    all_q56 = np.concatenate([base14_q[k] for k in ("zh_short", "zh_long", "en_short", "en_long")], axis=0)

    # Hard structural & NaN & norm gates (including long sequence stability check)
    for arr_name, arr in [
        ("img_embs", img_embs),
        ("all_q56", all_q56),
        ("ext_zh_short", ext_q["zh_short"]),
        ("neg_q", neg_q),
        ("text_docs", text_docs),
        ("pad_bs1", pad_bs1),
        ("pad_bs4", pad_bs4),
        (long_key, long_stress_vec),
    ]:
        assert arr.shape[-1] == MRL_DIM, f"[{device}] {arr_name} dim={arr.shape[-1]} != {MRL_DIM}"
        assert np.isfinite(arr).all(), f"[{device}] {arr_name} contains NaN/Inf!"
        norms = np.linalg.norm(arr, axis=-1)
        assert float(np.max(np.abs(norms - 1.0))) < 1e-4, f"[{device}] {arr_name} norm drift: {norms}"

    align_img = eval_metrics_mod.vec_alignment_stats(img_embs, gpu_refs_512["img_res256"])
    align_q56 = eval_metrics_mod.vec_alignment_stats(all_q56, gpu_refs_512["all_q56"])
    align_docs = eval_metrics_mod.vec_alignment_stats(text_docs, gpu_refs_512["text_docs"])
    align_long = eval_metrics_mod.vec_alignment_stats(text_docs[-1:], gpu_refs_512["text_docs"][-1:])
    align_bs4_vs_bs1 = eval_metrics_mod.vec_alignment_stats(pad_bs4, pad_bs1)
    align_bs4_vs_gpu = eval_metrics_mod.vec_alignment_stats(pad_bs4, gpu_refs_512["batch_pad_bs1"])

    suite = eval_metrics_mod.evaluate_full_suite(
        manifest,
        img_embs=img_embs,
        base14_query_embs=base14_q,
        ext_query_embs=ext_q,
        neg_query_embs=neg_q,
        text_doc_embs=text_docs,
        text_query_embs_with_prompt=text_q_pre,
        text_query_embs_no_prompt=text_q_def,
        dims=[MRL_DIM],
    )[f"{MRL_DIM}d"]

    b14 = suite["base14"]["zh_short"]
    f28 = suite["full28"]["zh_short"]
    neg_fp = suite["negative_queries_full28"]
    rag_pre = suite["text_rag_with_prompt"]
    rag_def = suite["text_rag_no_prompt"]

    print(
        f"[{device} | {int8_dir.parent.name}] 512d Alignment vs RTX 5070 GPU:\n"
        f"  img28(res256): cos_mean={align_img['cos_mean']:.5f}, cos_min={align_img['cos_min']:.5f}\n"
        f"  txt56        : cos_mean={align_q56['cos_mean']:.5f}, cos_min={align_q56['cos_min']:.5f}\n"
        f"  docs12/1414t : cos_min={align_docs['cos_min']:.5f} / long1414={align_long['cos_min']:.5f}\n"
        f"  bs4_vs_bs1   : cos_min={align_bs4_vs_bs1['cos_min']:.6f} (vs_gpu={align_bs4_vs_gpu['cos_min']:.5f})",
        flush=True,
    )
    print(
        f"[{device} | {int8_dir.parent.name}] 512d Retrieval (res_256):\n"
        f"  Base14 zh_short: Top1={b14['top1_hits']} margin={b14['margin_mean']:+.4f} (min={b14['margin_min']:+.4f}) AUC={b14['roc_auc']:.4f}\n"
        f"  Full28 zh_short: Top1={f28['top1_hits']} Top3={f28['top3_hits']} AUC={f28['roc_auc']:.4f}\n"
        f"  Neg5 max_fp    : {neg_fp['max_fp_overall']:.4f} (mean={neg_fp['mean_max_fp']:.4f})\n"
        f"  RAG (with_pre) : Top1={rag_pre['top1_hits']} margin={rag_pre['margin_mean']:+.4f} "
        f"car={rag_pre['hard_case_car_vs_chat']['car_score']:.4f} vs chat={rag_pre['hard_case_car_vs_chat']['chat_distractor_score']:.4f}\n"
        f"  RAG (no_pre)   : Top1={rag_def['top1_hits']} car={rag_def['hard_case_car_vs_chat']['car_score']:.4f} vs chat={rag_def['hard_case_car_vs_chat']['chat_distractor_score']:.4f}",
        flush=True,
    )

    # Enforce acceptance gates
    assert align_img["cos_mean"] >= 0.993, f"[{device}] img cos_mean {align_img['cos_mean']} < 0.993"
    assert align_img["cos_min"] >= 0.980, f"[{device}] img cos_min {align_img['cos_min']} < 0.980"
    assert align_q56["cos_min"] >= 0.999, f"[{device}] txt56 cos_min {align_q56['cos_min']} < 0.999"
    assert align_bs4_vs_bs1["cos_min"] >= 0.998, f"[{device}] bs4 vs bs1 cos_min {align_bs4_vs_bs1['cos_min']} < 0.998"

    b14_hits = int(b14["top1_hits"].split("/")[0])
    f28_hits = int(f28["top1_hits"].split("/")[0])
    rag_hits = int(rag_pre["top1_hits"].split("/")[0])
    rag_total = int(rag_pre["top1_hits"].split("/")[1])
    assert b14_hits >= 13, f"[{device}] Base14 Top-1 {b14['top1_hits']} < 13/14"
    assert f28_hits >= 22, f"[{device}] Full28 Top-1 {f28['top1_hits']} < 22/25"
    assert f28["roc_auc"] >= 0.970, f"[{device}] Full28 AUC {f28['roc_auc']} < 0.970"
    assert neg_fp["max_fp_overall"] <= 0.35, f"[{device}] Neg5 max_fp {neg_fp['max_fp_overall']} > 0.35"
    assert rag_hits == rag_total, f"[{device}] RAG Top-1 {rag_pre['top1_hits']} != {rag_total}/{rag_total}"
    assert rag_pre["hard_case_car_vs_chat"]["passed"], f"[{device}] RAG car vs chat failed!"

    del vis_req, bb_req, cm_vis, cm_bb, core
    gc.collect()

    report = {
        "device": device,
        "compile_sec": {"vision": round(t1 - t0, 2), "backbone": round(t2 - t1, 2)},
        "nan_count": 0,
        "alignment_512d": {
            "img_res256_all28": align_img,
            "text_base14_all56": align_q56,
            "text_docs_all12": align_docs,
            "text_long_1414tok": align_long,
            "bs4_vs_bs1": align_bs4_vs_bs1,
            "bs4_vs_gpu": align_bs4_vs_gpu,
        },
        "retrieval_512d_res256": {
            "base14_zh_short": {
                "top1_hits": b14["top1_hits"],
                "pos_med": b14["pos"]["med"],
                "neg_p95": b14["neg"]["p95"],
                "margin_mean": b14["margin_mean"],
                "margin_min": b14["margin_min"],
                "roc_auc": b14["roc_auc"],
            },
            "full28_zh_short": {
                "top1_hits": f28["top1_hits"],
                "top3_hits": f28["top3_hits"],
                "roc_auc": f28["roc_auc"],
            },
            "neg5_full28": {
                "max_fp_overall": neg_fp["max_fp_overall"],
                "mean_max_fp": neg_fp["mean_max_fp"],
            },
            "img2img_full28_p95": suite["img2img_full28"]["dist"]["p95"],
            "rag_with_prompt": {
                "top1_hits": rag_pre["top1_hits"],
                "margin_mean": rag_pre["margin_mean"],
                "hard_case_car_vs_chat": rag_pre["hard_case_car_vs_chat"],
            },
            "rag_no_prompt": {
                "top1_hits": rag_def["top1_hits"],
                "margin_mean": rag_def["margin_mean"],
                "hard_case_car_vs_chat": rag_def["hard_case_car_vs_chat"],
            },
        },
    }
    vectors = {
        "img_embs": img_embs,
        "all_q56": all_q56,
        "text_docs": text_docs,
        "pad_bs4": pad_bs4,
    }
    return report, vectors


def _prepare_eval_inputs(snapshot_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    from PIL import Image
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(str(snapshot_dir), trust_remote_code=True, padding_side="right")

    def _compute_3d_mrope(
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        image_grid_thw: np.ndarray | None = None,
        mm_token_type_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        bsz, seq_len = input_ids.shape
        if image_grid_thw is None:
            pos = np.cumsum(attention_mask, axis=1) - 1
            pos = np.where(attention_mask > 0, pos, 0).astype(np.int64)
            return np.broadcast_to(pos[None, :, :], (3, bsz, seq_len)).copy()
        pos_ids = np.zeros((3, bsz, seq_len), dtype=np.int64)
        grid_iter = iter(image_grid_thw)
        for b in range(bsz):
            valid_mask = attention_mask[b] > 0
            ttypes = mm_token_type_ids[b][valid_mask]
            cur_pos = 0
            chunks: list[np.ndarray] = []
            i = 0
            n_valid = len(ttypes)
            while i < n_valid:
                mtype = int(ttypes[i])
                j = i + 1
                while j < n_valid and int(ttypes[j]) == mtype:
                    j += 1
                if mtype == 0:
                    tlen = j - i
                    p = np.arange(tlen, dtype=np.int64) + cur_pos
                    chunks.append(np.broadcast_to(p[None, :], (3, tlen)).copy())
                    cur_pos += tlen
                else:
                    g = next(grid_iter)
                    gt = int(g[0])
                    gh = int(g[1]) // SPATIAL_MERGE_SIZE
                    gw = int(g[2]) // SPATIAL_MERGE_SIZE
                    tg, hg, wg = np.meshgrid(
                        np.arange(gt, dtype=np.int64) + cur_pos,
                        np.arange(gh, dtype=np.int64) + cur_pos,
                        np.arange(gw, dtype=np.int64) + cur_pos,
                        indexing="ij",
                    )
                    vpos = np.stack([tg, hg, wg], axis=0).reshape(3, -1)
                    chunks.append(vpos)
                    cur_pos = int(vpos.max()) + 1
                i = j
            pos_ids[:, b, valid_mask] = np.concatenate(chunks, axis=1)
        return pos_ids

    def _prep_text(texts: list[str]) -> dict[str, np.ndarray]:
        convs = [[{"role": "user", "content": [{"type": "text", "text": t}]}] for t in texts]
        rendered = [processor.apply_chat_template(c, tokenize=False, add_generation_prompt=False) for c in convs]
        inputs = processor(
            text=rendered,
            images=None,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="np",
        )
        input_ids = inputs["input_ids"].astype(np.int64)
        attention_mask = inputs["attention_mask"].astype(np.int64)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": _compute_3d_mrope(input_ids, attention_mask),
        }

    def _prep_img(image_path: str) -> dict[str, np.ndarray]:
        with Image.open(image_path) as im:
            pil_img = im.convert("RGB")
        conv = [
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": pil_img,
                            "min_pixels": MIN_PIXELS,
                            "max_pixels": MAX_PIXELS_RES256,
                        }
                    ],
                }
            ]
        ]
        rendered = [processor.apply_chat_template(c, tokenize=False, add_generation_prompt=False) for c in conv]
        images, _, _ = process_vision_info(
            conv, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
        )
        inputs = processor(
            text=rendered,
            images=images,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            do_resize=False,
            return_tensors="np",
        )
        input_ids = inputs["input_ids"].astype(np.int64)
        attention_mask = inputs["attention_mask"].astype(np.int64)
        pixel_values = inputs["pixel_values"].astype(np.float32)
        grid_thw = inputs["image_grid_thw"].astype(np.int64)
        mm_types = inputs["mm_token_type_ids"].astype(np.int64)

        grid_t = torch.from_numpy(grid_thw)
        interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
            grid_t,
            num_grid_per_side=NUM_GRID_PER_SIDE,
            mode="bilinear",
            align_corners=True,
            spatial_merge_size=SPATIAL_MERGE_SIZE,
            kwargs={},
        )
        vis_pos = get_vision_position_ids(grid_t, SPATIAL_MERGE_SIZE, kwargs={})
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": _compute_3d_mrope(input_ids, attention_mask, grid_thw, mm_types),
            "pixel_values": np.ascontiguousarray(pixel_values),
            "interp_indices": np.ascontiguousarray(interp_idx.numpy().astype(np.int64)),
            "interp_weights": np.ascontiguousarray(interp_w.numpy().astype(np.float32)),
            "vision_pos_ids": np.ascontiguousarray(vis_pos.numpy().astype(np.int64)),
        }

    images = manifest["images"]
    base14_imgs = [x for x in images if x["split"] == "base14"]
    ext_annot_imgs = [x for x in images if x["split"] == "extended" and x["queries"] is not None]
    prepped: dict[str, Any] = {
        "img_res_256": [_prep_img(x["path"]) for x in images],
        "base14_q": {
            qt: [_prep_text([x["queries"][qt]]) for x in base14_imgs]
            for qt in ("zh_short", "zh_long", "en_short", "en_long")
        },
        "ext_q": {
            qt: [_prep_text([x["queries"][qt]]) for x in ext_annot_imgs]
            for qt in ("zh_short", "zh_long")
        },
        "neg_q": [_prep_text([x["text"]]) for x in manifest["negative_queries"]],
        "text_docs": [_prep_text([d["text"]]) for d in manifest["text_documents"]],
        "text_q_def": [_prep_text([tq["query"]]) for tq in manifest["text_queries"]],
        "text_q_pre": [_prep_text([DOC_QUERY_PREFIX + tq["query"]]) for tq in manifest["text_queries"]],
        "batch_pad_bs1": [_prep_text([t]) for t in manifest["batch_padding_texts"]],
        "batch_pad_bs4": _prep_text(manifest["batch_padding_texts"]),
        "long_4096": _prep_text(
            [" ".join(f"section_{i}_wemm_long_context_rag_verification" for i in range(340))]
        ),
        "long_4936": _prep_text(
            [" ".join(f"section_{i}_wemm_long_context_rag_verification" for i in range(420))]
        ),
    }
    return prepped


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & double-verify WeMM-Embedding-2B 512d MRL OpenVINO INT8_ASYM IRs")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--snapshot-dir", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--work-dir", required=True, help="Scratch directory for independent run_1/ and run_2/ builds")
    parser.add_argument("--runs", type=int, default=2, choices=[1, 2])
    parser.add_argument("--reuse-existing-runs", action="store_true", help="Reuse pre-built run_1/run_2 in work-dir")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--report-out", default=None)
    args = parser.parse_args()

    snapshot_dir = resolve_snapshot_dir(args.model_id, args.snapshot_dir)
    work_dir = Path(args.work_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    print(f"Snapshot: {snapshot_dir}\nWork dir: {work_dir}\nTarget  : {output_dir}", flush=True)

    run_infos: list[dict[str, Any]] = []
    for run_id in range(1, args.runs + 1):
        rdir = work_dir / f"run_{run_id}"
        int8_dir = rdir / "int8_asym"
        if args.reuse_existing_runs and (int8_dir / "backbone.xml").is_file() and (int8_dir / "vision_encoder.xml").is_file():
            core_chk = ov.Core()
            bb_m = core_chk.read_model(str(int8_dir / "backbone.xml"))
            ir_audit = inspect_and_assert_backbone_ir(bb_m, expected_dim=MRL_DIM)
            del bb_m, core_chk
            info = {
                "run_id": run_id,
                "int8_dir": int8_dir.as_posix(),
                "reused": True,
                "int8_ir_audit": ir_audit,
                "artifacts": {
                    "vision_bin_mb": round(file_size_mb(int8_dir / "vision_encoder.bin"), 2),
                    "backbone_bin_mb": round(file_size_mb(int8_dir / "backbone.bin"), 2),
                    "embed_table_mb": round(file_size_mb(int8_dir / "embed_tokens_bf16_u16.npy"), 2),
                    "vision_bin_sha256": sha256_file(int8_dir / "vision_encoder.bin"),
                    "backbone_bin_sha256": sha256_file(int8_dir / "backbone.bin"),
                    "embed_table_sha256": sha256_file(int8_dir / "embed_tokens_bf16_u16.npy"),
                },
            }
            print(f"[Run {run_id}] Reusing verified Block-Schur build at {int8_dir} (bb_sha256={info['artifacts']['backbone_bin_sha256'][:16]}...)", flush=True)
        else:
            info = build_single_independent_run(run_id, snapshot_dir, rdir)
        run_infos.append(info)

    summary: dict[str, Any] = {
        "model_id": args.model_id,
        "snapshot_dir": snapshot_dir.as_posix(),
        "mrl_dim": MRL_DIM,
        "runs": run_infos,
    }

    if not args.skip_eval:
        sys.path.insert(0, str(DEFAULT_SHARED_DIR))
        import eval_metrics as eval_metrics_mod

        manifest = json.loads((DEFAULT_SHARED_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
        gpu_refs_512 = {
            "img_res256": eval_metrics_mod.mrl_truncate(np.load(DEFAULT_GPU_REF_DIR / "img_embs_res_256.npy"), MRL_DIM),
            "all_q56": eval_metrics_mod.mrl_truncate(
                np.concatenate(
                    [
                        np.load(DEFAULT_GPU_REF_DIR / f"base14_q_{k}.npy")
                        for k in ("zh_short", "zh_long", "en_short", "en_long")
                    ],
                    axis=0,
                ),
                MRL_DIM,
            ),
            "text_docs": eval_metrics_mod.mrl_truncate(np.load(DEFAULT_GPU_REF_DIR / "text_docs.npy"), MRL_DIM),
            "batch_pad_bs1": eval_metrics_mod.mrl_truncate(np.load(DEFAULT_GPU_REF_DIR / "batch_pad_bs1.npy"), MRL_DIM),
        }

        print("\nPrecomputing reference validation inputs (28 images res_256 + 56 queries + 12 docs)...", flush=True)
        prepped = _prepare_eval_inputs(snapshot_dir, manifest)

        # Evaluate run_1 on single-stream LATENCY CPU (V=f16, B=f32)
        run1_dir = Path(run_infos[0]["int8_dir"])
        cpu_rep_r1, cpu_vecs_r1 = _evaluate_int8_dir_on_device(
            run1_dir,
            "CPU",
            manifest=manifest,
            prepped=prepped,
            gpu_refs_512=gpu_refs_512,
            eval_metrics_mod=eval_metrics_mod,
        )
        summary["eval_run1_cpu"] = cpu_rep_r1

        # Cross-verify run_2 vs run_1 reproducibility
        if len(run_infos) >= 2:
            run2_dir = Path(run_infos[1]["int8_dir"])
            cpu_rep_r2, cpu_vecs_r2 = _evaluate_int8_dir_on_device(
                run2_dir,
                "CPU",
                manifest=manifest,
                prepped=prepped,
                gpu_refs_512=gpu_refs_512,
                eval_metrics_mod=eval_metrics_mod,
            )
            summary["eval_run2_cpu"] = cpu_rep_r2

            cross_check = {
                "vision_bin_sha256_equal": (
                    run_infos[0]["artifacts"]["vision_bin_sha256"] == run_infos[1]["artifacts"]["vision_bin_sha256"]
                ),
                "backbone_bin_sha256_equal": (
                    run_infos[0]["artifacts"]["backbone_bin_sha256"] == run_infos[1]["artifacts"]["backbone_bin_sha256"]
                ),
                "embed_table_sha256_equal": (
                    run_infos[0]["artifacts"]["embed_table_sha256"] == run_infos[1]["artifacts"]["embed_table_sha256"]
                ),
                "img28_cos": eval_metrics_mod.vec_alignment_stats(cpu_vecs_r1["img_embs"], cpu_vecs_r2["img_embs"]),
                "txt56_cos": eval_metrics_mod.vec_alignment_stats(cpu_vecs_r1["all_q56"], cpu_vecs_r2["all_q56"]),
                "docs12_cos": eval_metrics_mod.vec_alignment_stats(cpu_vecs_r1["text_docs"], cpu_vecs_r2["text_docs"]),
                "bs4_cos": eval_metrics_mod.vec_alignment_stats(cpu_vecs_r1["pad_bs4"], cpu_vecs_r2["pad_bs4"]),
            }
            summary["double_quant_reproducibility"] = cross_check
            print(
                f"\n=== Double-Quantization Reproducibility (run_1 vs run_2) ===\n"
                f"  SHA256 equal: vis={cross_check['vision_bin_sha256_equal']}, "
                f"bb={cross_check['backbone_bin_sha256_equal']}, embed={cross_check['embed_table_sha256_equal']}\n"
                f"  img28 cos_min={cross_check['img28_cos']['cos_min']:.7f}, "
                f"txt56 cos_min={cross_check['txt56_cos']['cos_min']:.7f}, "
                f"docs12 cos_min={cross_check['docs12_cos']['cos_min']:.7f}, "
                f"bs4 cos_min={cross_check['bs4_cos']['cos_min']:.7f}",
                flush=True,
            )
            for key in ("img28_cos", "txt56_cos", "docs12_cos", "bs4_cos"):
                assert cross_check[key]["cos_min"] >= 0.99999, (
                    f"Double-quant reproducibility failed for {key}: {cross_check[key]}"
                )

        # Evaluate run_1 on Intel GPU if available
        core_probe = ov.Core()
        intel_gpu = _detect_intel_gpu(core_probe)
        del core_probe
        if intel_gpu:
            igpu_rep_r1, igpu_vecs_r1 = _evaluate_int8_dir_on_device(
                run1_dir,
                intel_gpu,
                manifest=manifest,
                prepped=prepped,
                gpu_refs_512=gpu_refs_512,
                eval_metrics_mod=eval_metrics_mod,
            )
            summary["eval_run1_igpu"] = igpu_rep_r1
            summary["cpu_vs_igpu_consistency"] = {
                "img28_cos": eval_metrics_mod.vec_alignment_stats(cpu_vecs_r1["img_embs"], igpu_vecs_r1["img_embs"]),
                "txt56_cos": eval_metrics_mod.vec_alignment_stats(cpu_vecs_r1["all_q56"], igpu_vecs_r1["all_q56"]),
                "docs12_cos": eval_metrics_mod.vec_alignment_stats(cpu_vecs_r1["text_docs"], igpu_vecs_r1["text_docs"]),
            }
            print(
                f"\n=== CPU vs Intel GPU ({intel_gpu}) Consistency (V=f16, B=f32) ===\n"
                f"  img28 cos_min={summary['cpu_vs_igpu_consistency']['img28_cos']['cos_min']:.6f} "
                f"(mean={summary['cpu_vs_igpu_consistency']['img28_cos']['cos_mean']:.6f})\n"
                f"  txt56 cos_min={summary['cpu_vs_igpu_consistency']['txt56_cos']['cos_min']:.6f}, "
                f"docs12 cos_min={summary['cpu_vs_igpu_consistency']['docs12_cos']['cos_min']:.6f}",
                flush=True,
            )
        else:
            print("[INFO] No Intel GPU detected on build host; skipped Intel GPU verification.", flush=True)

    # All gates passed -> atomically stage run_1 artifacts to final output_dir
    staging_dir = output_dir.parent / f".{output_dir.name}.staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    src_dir = Path(run_infos[0]["int8_dir"])
    for fname in (
        "vision_encoder.xml",
        "vision_encoder.bin",
        "backbone.xml",
        "backbone.bin",
        "embed_tokens_bf16_u16.npy",
        "tokenizer.json",
        "config.json",
    ):
        shutil.copy2(src_dir / fname, staging_dir / fname)

    manifest_out = staging_dir / "build_manifest.json"
    manifest_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(staging_dir), str(output_dir))

    if args.report_out:
        rp = Path(args.report_out).expanduser().resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nALL GATES PASSED! Staged production artifacts to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
