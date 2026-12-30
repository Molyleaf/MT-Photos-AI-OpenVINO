"""Pure OpenCV + NumPy + tokenizers preprocessing for tencent/WeMM-Embedding-2B (zero torch/PIL/transformers)."""

from __future__ import annotations

import base64
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tokenizers import Tokenizer, normalizers

from app.config import (
    DEFAULT_EMBEDDING_MAX_PIXELS,
    DEFAULT_EMBEDDING_MIN_PIXELS,
    EMBEDDING_DIMS,
    LOG_NAMESPACE,
)
from app.image_io import as_contiguous_bgr_uint8

LOG = logging.getLogger(f"{LOG_NAMESPACE}.wemm")

DEFAULT_MIN_PIXELS = DEFAULT_EMBEDDING_MIN_PIXELS
DEFAULT_MAX_PIXELS = DEFAULT_EMBEDDING_MAX_PIXELS

DEFAULT_PATCH_SIZE = 16
DEFAULT_SPATIAL_MERGE_SIZE = 2
DEFAULT_TEMPORAL_PATCH_SIZE = 2
DEFAULT_NUM_GRID_PER_SIDE = 48  # sqrt(2304)
MAX_ASPECT_RATIO = 200

DEFAULT_EOS_TOKEN_ID = 248044
DEFAULT_PAD_TOKEN_ID = 248044
DEFAULT_IM_START_TOKEN_ID = 248045
DEFAULT_IM_END_TOKEN_ID = 248046
DEFAULT_VISION_START_TOKEN_ID = 248053
DEFAULT_VISION_END_TOKEN_ID = 248054
DEFAULT_IMAGE_TOKEN_ID = 248056
DEFAULT_EMBEDDING_TOKEN_ID = 248077
DEFAULT_USER_TOKEN_ID = 846
DEFAULT_NEWLINE_TOKEN_ID = 198


@dataclass(frozen=True, slots=True)
class WeMMSpecialTokens:
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID
    im_start_token_id: int = DEFAULT_IM_START_TOKEN_ID
    im_end_token_id: int = DEFAULT_IM_END_TOKEN_ID
    vision_start_token_id: int = DEFAULT_VISION_START_TOKEN_ID
    vision_end_token_id: int = DEFAULT_VISION_END_TOKEN_ID
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID
    embedding_token_id: int = DEFAULT_EMBEDDING_TOKEN_ID
    user_token_id: int = DEFAULT_USER_TOKEN_ID
    newline_token_id: int = DEFAULT_NEWLINE_TOKEN_ID


@dataclass(frozen=True, slots=True)
class WeMMConfig:
    patch_size: int = DEFAULT_PATCH_SIZE
    spatial_merge_size: int = DEFAULT_SPATIAL_MERGE_SIZE
    temporal_patch_size: int = DEFAULT_TEMPORAL_PATCH_SIZE
    num_grid_per_side: int = DEFAULT_NUM_GRID_PER_SIDE
    vocab_size: int = 248078
    tokens: WeMMSpecialTokens = WeMMSpecialTokens()


@dataclass(frozen=True, slots=True)
class PreprocessedWeMMImage:
    pixel_values: np.ndarray  # [N_patches, 1536] float32
    interp_indices: np.ndarray  # [N_patches, 4] int64
    interp_weights: np.ndarray  # [N_patches, 4] float32
    vision_pos_ids: np.ndarray  # [N_patches, 2] int64
    grid_h: int
    grid_w: int
    num_image_tokens: int


def resolve_wemm_model_files(base_dir: Path) -> dict[str, Path]:
    """Locate WeMM-Embedding-2B OpenVINO IR assets under `<dir>` or `<dir>/ov`."""
    search_dirs = [base_dir]
    if base_dir.name != "ov":
        search_dirs.append(base_dir / "ov")
    else:
        search_dirs.append(base_dir.parent)

    def _find(filename: str) -> Path:
        for directory in search_dirs:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        return (base_dir / filename) if base_dir.name == "ov" else (base_dir / "ov" / filename)

    return {
        "vision_xml": _find("vision_encoder.xml"),
        "vision_bin": _find("vision_encoder.bin"),
        "backbone_xml": _find("backbone.xml"),
        "backbone_bin": _find("backbone.bin"),
        "embed_table": _find("embed_tokens_bf16_u16.npy"),
        "tokenizer": _find("tokenizer.json"),
        "config": _find("config.json"),
    }


def load_wemm_config(model_dir: Path) -> WeMMConfig:
    """Parse vision/text metadata and special token IDs from config.json."""
    config_path = resolve_wemm_model_files(model_dir)["config"]
    if not config_path.is_file():
        LOG.warning("config.json missing at %s; using default WeMM-Embedding-2B config.", config_path)
        return WeMMConfig()
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config") or {}
        vis_cfg = cfg.get("vision_config") or {}
        num_pos = int(vis_cfg.get("num_position_embeddings", DEFAULT_NUM_GRID_PER_SIDE**2))
        num_grid_per_side = max(1, int(math.isqrt(num_pos)))
        eos_id = int(text_cfg.get("eos_token_id") or DEFAULT_EOS_TOKEN_ID)
        pad_raw = text_cfg.get("pad_token_id")
        pad_id = int(pad_raw) if pad_raw is not None else eos_id
        tokens = WeMMSpecialTokens(
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            vision_start_token_id=int(cfg.get("vision_start_token_id", DEFAULT_VISION_START_TOKEN_ID)),
            vision_end_token_id=int(cfg.get("vision_end_token_id", DEFAULT_VISION_END_TOKEN_ID)),
            image_token_id=int(cfg.get("image_token_id", DEFAULT_IMAGE_TOKEN_ID)),
        )
        return WeMMConfig(
            patch_size=int(vis_cfg.get("patch_size", DEFAULT_PATCH_SIZE)),
            spatial_merge_size=int(vis_cfg.get("spatial_merge_size", DEFAULT_SPATIAL_MERGE_SIZE)),
            temporal_patch_size=int(vis_cfg.get("temporal_patch_size", DEFAULT_TEMPORAL_PATCH_SIZE)),
            num_grid_per_side=num_grid_per_side,
            vocab_size=int(text_cfg.get("vocab_size", 248078)),
            tokens=tokens,
        )
    except Exception as exc:
        LOG.warning("Failed to parse %s: %s; using default WeMM config.", config_path, exc)
        return WeMMConfig()


def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = DEFAULT_PATCH_SIZE * DEFAULT_SPATIAL_MERGE_SIZE,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> tuple[int, int]:
    """
    Aspect-ratio-preserving dynamic resolution resize matching official qwen_vl_utils.smart_resize:
      1. Both target height and width are positive multiples of `factor` (32 for Qwen3.5 ViT).
      2. Total pixels lie within [min_pixels, max_pixels] while preserving aspect ratio.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: height={height}, width={width}")
    if max_pixels < min_pixels:
        raise ValueError(f"max_pixels ({max_pixels}) must be >= min_pixels ({min_pixels})")
    if max(height, width) / min(height, width) > MAX_ASPECT_RATIO:
        raise ValueError(
            f"Absolute aspect ratio must be <= {MAX_ASPECT_RATIO}, got {max(height, width) / min(height, width):.2f}"
        )

    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, _floor_by_factor(height / beta, factor))
        w_bar = max(factor, _floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return int(h_bar), int(w_bar)


def _pil_bicubic_matrix(in_size: int, out_size: int) -> np.ndarray:
    """
    Build a Pillow-compatible Keys cubic (a=-0.5) 1D resampling matrix `[out_size, in_size]`
    with anti-aliasing support scaling on downsampling (zero PIL dependency, BLAS-accelerated).
    Matches Pillow Resample.c `precompute_coeffs`: xmin/xmax use floor(center +/- support + 0.5).
    """
    scale = in_size / float(out_size)
    filter_scale = max(scale, 1.0)
    support = 2.0 * filter_scale

    centers = (np.arange(out_size, dtype=np.float64) + 0.5) * scale
    left = np.maximum(0, np.floor(centers - support + 0.5).astype(np.int64))
    right = np.minimum(in_size, np.floor(centers + support + 0.5).astype(np.int64))
    max_k = max(1, int(np.max(right - left)))

    offsets = np.arange(max_k, dtype=np.int64)[None, :]
    coords = left[:, None] + offsets
    valid = coords < right[:, None]
    safe_coords = np.clip(coords, 0, in_size - 1)

    # Keys cubic kernel (a = -0.5), matching Pillow bicubic_filter
    x = np.abs((safe_coords + 0.5 - centers[:, None]) / filter_scale)
    w = np.where(
        x < 1.0,
        (1.5 * x - 2.5) * x * x + 1.0,
        np.where(
            x < 2.0,
            ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0,
            0.0,
        ),
    )
    w = np.where(valid, w, 0.0)
    w_sum = np.sum(w, axis=1, keepdims=True)
    w = np.divide(w, np.maximum(w_sum, 1e-12))

    mat = np.zeros((out_size, in_size), dtype=np.float64)
    r_idx, k_idx = np.nonzero(valid)
    mat[r_idx, coords[r_idx, k_idx].astype(np.intp)] = w[r_idx, k_idx]
    return mat.astype(np.float32)


def _resize_rgb_bicubic_antialiased(image_rgb: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Anti-aliased bicubic RGB resize matching PIL.Image.Resampling.BICUBIC (99.95%~100% bit-exact).
    Matches Pillow's two-pass uint8 quantization (horizontal clamp+round before vertical pass)
    via separable BLAS matrix multiplications (tiny RAM footprint even at 4K/10K, zero PIL).
    """
    src_h, src_w = image_rgb.shape[:2]
    if src_h == target_h and src_w == target_w:
        return image_rgb

    # Transpose to CHW [3, H, W] so each channel can run through BLAS SGEMM directly
    chw = np.ascontiguousarray(np.transpose(image_rgb, (2, 0, 1)), dtype=np.float32)
    if target_w != src_w:
        wx_t = np.ascontiguousarray(_pil_bicubic_matrix(src_w, target_w).T)  # [src_w, target_w]
        chw = np.clip(np.floor(chw @ wx_t + 0.5), 0.0, 255.0)  # [3, src_h, target_w]
    if target_h != src_h:
        wy = _pil_bicubic_matrix(src_h, target_h)  # [target_h, src_h]
        chw = np.clip(np.floor(wy @ chw + 0.5), 0.0, 255.0)  # [3, target_h, target_w]
    return np.transpose(chw, (1, 2, 0)).astype(np.uint8)


def _bilinear_axis_taps_weights(
    index: np.ndarray,
    size: int,
    side: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy equivalent of transformers._interpolation_axis_taps_weights(bilinear, align_corners=True)."""
    idx_f = index.astype(np.float32)
    denom = float(max(1, size - 1))
    src = idx_f * float(side - 1) / denom
    floor = np.floor(src)
    offsets = np.array([0, 1], dtype=np.int64)
    taps = np.clip(floor.astype(np.int64)[:, None] + offsets[None, :], 0, side - 1)
    dist = np.abs(src[:, None] - floor[:, None] - offsets[None, :].astype(np.float32))
    weights = np.clip(1.0 - dist, 0.0, None).astype(np.float32)
    return taps, weights


def compute_vision_interp_and_pos(
    grid_h: int,
    grid_w: int,
    *,
    num_grid_per_side: int = DEFAULT_NUM_GRID_PER_SIDE,
    spatial_merge_size: int = DEFAULT_SPATIAL_MERGE_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 2D bilinear position-embedding interpolation indices/weights and 2D rotary
    vision_pos_ids in spatial-merge-block order (exact match to transformers Qwen3.5 ViT).
    """
    merge = spatial_merge_size
    num_patches = grid_h * grid_w
    within = np.arange(num_patches, dtype=np.int64)
    blocks_w = grid_w // merge

    in_col = within % merge
    in_row = (within // merge) % merge
    block_col = (within // (merge * merge)) % blocks_w
    block_row = within // (merge * merge * blocks_w)
    row = block_row * merge + in_row
    col = block_col * merge + in_col

    h_taps, h_weights = _bilinear_axis_taps_weights(row, grid_h, num_grid_per_side)
    w_taps, w_weights = _bilinear_axis_taps_weights(col, grid_w, num_grid_per_side)

    interp_indices = np.ascontiguousarray(
        (h_taps[:, :, None] * num_grid_per_side + w_taps[:, None, :]).reshape(-1, 4),
        dtype=np.int64,
    )
    interp_weights = np.ascontiguousarray(
        (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4),
        dtype=np.float32,
    )
    vision_pos_ids = np.ascontiguousarray(np.stack([row, col], axis=-1), dtype=np.int64)
    return interp_indices, interp_weights, vision_pos_ids


def preprocess_image(
    image: np.ndarray,
    *,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    config: WeMMConfig | None = None,
) -> PreprocessedWeMMImage:
    """
    Pure OpenCV/NumPy image preprocessor matching WeMM-Embedding-2B (Qwen3.5 ViT):
    - Dynamic aspect-ratio-preserving smart_resize (res_256 default: max_pixels=262144 -> ~512x512).
    - BGR -> RGB, anti-aliased bicubic resize, rescale 1/255, normalize (x - 0.5) / 0.5.
    - Spatial-merge-block patchify with temporal_patch_size=2 replication -> [N_patches, 1536].
    """
    cfg = config or WeMMConfig()
    patch_size = cfg.patch_size
    merge = cfg.spatial_merge_size
    temporal_patch_size = cfg.temporal_patch_size
    factor = patch_size * merge

    image_bgr = as_contiguous_bgr_uint8(image, context="WeMM vision")
    height, width = image_bgr.shape[:2]
    target_h, target_w = smart_resize(
        height,
        width,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if target_h != height or target_w != width:
        image_rgb = _resize_rgb_bicubic_antialiased(image_rgb, target_h, target_w)

    # rescale=1/255.0 then normalize mean=0.5, std=0.5 -> x * (2/255) - 1.0
    norm_hwc = image_rgb.astype(np.float32) * (2.0 / 255.0) - 1.0
    chw = np.transpose(norm_hwc, (2, 0, 1))  # [3, H, W]

    grid_h = target_h // patch_size
    grid_w = target_w // patch_size
    patches = chw.reshape(
        3,
        grid_h // merge,
        merge,
        patch_size,
        grid_w // merge,
        merge,
        patch_size,
    ).transpose(1, 4, 2, 5, 0, 3, 6)
    patches_t = np.repeat(patches[:, :, :, :, :, np.newaxis, :, :], temporal_patch_size, axis=5)
    pixel_values = np.ascontiguousarray(
        patches_t.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size),
        dtype=np.float32,
    )

    interp_indices, interp_weights, vision_pos_ids = compute_vision_interp_and_pos(
        grid_h,
        grid_w,
        num_grid_per_side=cfg.num_grid_per_side,
        spatial_merge_size=merge,
    )
    num_image_tokens = (grid_h // merge) * (grid_w // merge)
    return PreprocessedWeMMImage(
        pixel_values=pixel_values,
        interp_indices=interp_indices,
        interp_weights=interp_weights,
        vision_pos_ids=vision_pos_ids,
        grid_h=grid_h,
        grid_w=grid_w,
        num_image_tokens=num_image_tokens,
    )


def build_image_prompt_ids(
    grid_h: int,
    grid_w: int,
    *,
    spatial_merge_size: int = DEFAULT_SPATIAL_MERGE_SIZE,
    tokens: WeMMSpecialTokens = WeMMSpecialTokens(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build WeMM official single-image prompt tokens, attention_mask, and 3D M-RoPE position_ids:
      <|im_start|>user\n<|vision_start|><|image_pad|>...<|vision_end|><|im_end|>\n<embedding>
    """
    merged_h = grid_h // spatial_merge_size
    merged_w = grid_w // spatial_merge_size
    num_img_tokens = merged_h * merged_w

    prefix = [
        tokens.im_start_token_id,
        tokens.user_token_id,
        tokens.newline_token_id,
        tokens.vision_start_token_id,
    ]
    suffix = [
        tokens.vision_end_token_id,
        tokens.im_end_token_id,
        tokens.newline_token_id,
        tokens.embedding_token_id,
    ]
    row = [*prefix, *([tokens.image_token_id] * num_img_tokens), *suffix]
    input_ids = np.ascontiguousarray([row], dtype=np.int64)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)

    # 3D M-RoPE position_ids [3, 1, S]
    prefix_len = len(prefix)
    suffix_len = len(suffix)
    p_prefix = np.broadcast_to(np.arange(prefix_len, dtype=np.int64)[None, :], (3, prefix_len)).copy()

    cur_pos = prefix_len
    t_arr = np.array([cur_pos], dtype=np.int64)
    h_arr = np.arange(merged_h, dtype=np.int64) + cur_pos
    w_arr = np.arange(merged_w, dtype=np.int64) + cur_pos
    tg, hg, wg = np.meshgrid(t_arr, h_arr, w_arr, indexing="ij")
    p_vis = np.stack([tg, hg, wg], axis=0).reshape(3, -1)

    next_pos = int(p_vis.max()) + 1
    p_suffix = np.broadcast_to(
        (np.arange(suffix_len, dtype=np.int64) + next_pos)[None, :],
        (3, suffix_len),
    ).copy()

    pos_3d = np.concatenate([p_prefix, p_vis, p_suffix], axis=1)[:, np.newaxis, :]
    return input_ids, attention_mask, np.ascontiguousarray(pos_3d, dtype=np.int64)


def build_text_3d_position_ids(attention_mask: np.ndarray) -> np.ndarray:
    """Compute right-padded 3D M-RoPE position_ids [3, B, S] for text-only batches."""
    bsz, seq_len = attention_mask.shape
    pos = np.cumsum(attention_mask, axis=1) - 1
    pos = np.where(attention_mask > 0, pos, 0).astype(np.int64)
    return np.ascontiguousarray(np.broadcast_to(pos[None, :, :], (3, bsz, seq_len)).copy(), dtype=np.int64)


def format_query_text(text: str, prefix: str = "") -> str:
    """Apply optional text prefix if configured (WeMM default is bare text with empty prefix)."""
    raw = str(text or "")
    if not prefix:
        return raw
    if raw.lstrip().startswith(prefix.lstrip()):
        return raw
    return f"{prefix}{raw}"


def load_wemm_tokenizer(path: Path, *, max_length: int | None = None) -> Tokenizer:
    """
    Load WeMM-Embedding-2B tokenizer.json with exact transformers Qwen3.5 NFC normalizer parity.
    (The raw tokenizer.json ships a legacy Replace('\\n$', '') normalizer that transformers overrides
    to NFC so `<|im_end|>\\n<embedding>` and empty-text prompts match official AutoProcessor bit-for-bit.)
    """
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.normalizer = normalizers.NFC()
    if max_length is not None:
        tokenizer.enable_truncation(max_length=max_length)
    return tokenizer


def render_user_text(text: str, *, prefix: str = "") -> str:
    """
    Render official WeMM-Embedding-2B chat template for a single text user turn:
      <|im_start|>user\n{content.strip()}<|im_end|>\n
    (Trailing <embedding> token 248077 is automatically appended by tokenizer.json's TemplateProcessing.)
    """
    content = format_query_text(text, prefix).strip()
    return f"<|im_start|>user\n{content}<|im_end|>\n"


def truncate_token_ids(
    ids: list[int],
    *,
    max_length: int,
    embedding_token_id: int = DEFAULT_EMBEDDING_TOKEN_ID,
) -> list[int]:
    """Truncate a token sequence to `max_length`, preserving trailing <embedding> token when present."""
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if len(ids) <= max_length:
        return list(ids)
    if max_length >= 2 and ids[-1] == embedding_token_id:
        return [*ids[: max_length - 1], embedding_token_id]
    return list(ids[:max_length])


def l2_normalize_embedding(
    vector: np.ndarray,
    expected_dim: int = EMBEDDING_DIMS,
    *,
    target_dim: int | None = None,
) -> list[float]:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.shape[0] != expected_dim:
        raise RuntimeError(f"Invalid embedding dims: expected={expected_dim}, got={arr.shape[0]}")
    if not np.isfinite(arr).all():
        raise RuntimeError("Embedding output contains NaN or Inf.")
    if target_dim is not None:
        if target_dim < 1 or target_dim > expected_dim:
            raise ValueError(f"target_dim must be in [1, {expected_dim}], got {target_dim}")
        arr = arr[:target_dim]
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.astype(np.float32, copy=False).tolist()


def encode_embedding_base64(embedding: list[float] | np.ndarray) -> str:
    """Encode an embedding vector as OpenAI-compatible little-endian float32 Base64."""
    raw = np.asarray(embedding, dtype="<f4").tobytes()
    return base64.b64encode(raw).decode("ascii")
