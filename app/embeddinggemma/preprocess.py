from __future__ import annotations

import base64
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.config import DEFAULT_MAX_SOFT_TOKENS, EMBEDDING_DIMS, LOG_NAMESPACE
from app.image_io import as_contiguous_bgr_uint8

LOG = logging.getLogger(f"{LOG_NAMESPACE}.embeddinggemma")

PATCH_SIZE = 16
POOLING_KERNEL_SIZE = 3
SUPPORTED_SOFT_TOKENS = frozenset({70, 140, 280, 560, 1120})

DEFAULT_BOS_TOKEN_ID = 2
DEFAULT_EOS_TOKEN_ID = 1
DEFAULT_BOI_TOKEN_ID = 255999
DEFAULT_EOI_TOKEN_ID = 258882
DEFAULT_IMAGE_TOKEN_ID = 258880


@dataclass(frozen=True, slots=True)
class EmbeddingGemma2SpecialTokens:
    bos_token_id: int = DEFAULT_BOS_TOKEN_ID
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID
    boi_token_id: int = DEFAULT_BOI_TOKEN_ID
    eoi_token_id: int = DEFAULT_EOI_TOKEN_ID
    image_token_id: int = DEFAULT_IMAGE_TOKEN_ID


@dataclass(frozen=True, slots=True)
class PreprocessedEmbeddingImage:
    pixel_values: np.ndarray
    pixel_position_ids: np.ndarray
    num_soft_tokens: int


def resolve_model_files(base_dir: Path) -> dict[str, Path]:
    """Locate EmbeddingGemma 2 ONNX assets under `<dir>` or `<dir>/onnx`."""
    search_dirs = [base_dir]
    if base_dir.name != "onnx":
        search_dirs.append(base_dir / "onnx")
    else:
        search_dirs.append(base_dir.parent)

    def _find(filename: str) -> Path:
        for directory in search_dirs:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        return (base_dir / filename) if base_dir.name == "onnx" else (base_dir / "onnx" / filename)

    return {
        "vision_int8": _find("vision_encoder_quantized.onnx"),
        "model_int8": _find("model_quantized.onnx"),
        "vision_fp16": _find("vision_encoder_fp16.onnx"),
        "model_fp16": _find("model_fp16.onnx"),
        "config": _find("config.json"),
        "tokenizer": _find("tokenizer.json"),
    }


def load_special_tokens(model_dir: Path) -> EmbeddingGemma2SpecialTokens:
    config_path = resolve_model_files(model_dir)["config"]
    if not config_path.is_file():
        LOG.warning("config.json missing at %s; using default special token IDs.", config_path)
        return EmbeddingGemma2SpecialTokens()
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config") or {}
        return EmbeddingGemma2SpecialTokens(
            bos_token_id=int(text_cfg.get("bos_token_id", DEFAULT_BOS_TOKEN_ID)),
            eos_token_id=int(text_cfg.get("eos_token_id", DEFAULT_EOS_TOKEN_ID)),
            boi_token_id=int(cfg.get("boi_token_id", DEFAULT_BOI_TOKEN_ID)),
            eoi_token_id=int(cfg.get("eoi_token_id", DEFAULT_EOI_TOKEN_ID)),
            image_token_id=int(cfg.get("image_token_id", DEFAULT_IMAGE_TOKEN_ID)),
        )
    except Exception as exc:
        LOG.warning("Failed to parse %s: %s; using default special token IDs.", config_path, exc)
        return EmbeddingGemma2SpecialTokens()


def get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    patch_size: int = PATCH_SIZE,
    max_patches: int = DEFAULT_MAX_SOFT_TOKENS * (POOLING_KERNEL_SIZE**2),
    pooling_kernel_size: int = POOLING_KERNEL_SIZE,
) -> tuple[int, int]:
    """Match Hugging Face Gemma4 aspect-ratio-preserving patch-budget resize."""
    total_px = height * width
    if total_px <= 0:
        raise ValueError(f"Invalid image dimensions: height={height}, width={width}")
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / total_px)
    side_mult = pooling_kernel_size * patch_size

    target_height = int(math.floor((factor * height) / side_mult)) * side_mult
    target_width = int(math.floor((factor * width) / side_mult)) * side_mult

    if target_height == 0 and target_width == 0:
        raise ValueError(
            f"Attempting to resize to 0x0 image (side_mult={side_mult})."
        )

    max_side_length = (max_patches // (pooling_kernel_size**2)) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = min(int(math.floor(width / height)) * side_mult, max_side_length)
    elif target_width == 0:
        target_width = side_mult
        target_height = min(int(math.floor(height / width)) * side_mult, max_side_length)

    if target_height * target_width > target_px:
        raise ValueError(
            f"Resizing [{height}x{width}] -> [{target_height}x{target_width}] "
            f"exceeds max_patches={max_patches}"
        )
    return target_height, target_width


def preprocess_image(
    image: np.ndarray,
    *,
    patch_size: int = PATCH_SIZE,
    pooling_kernel_size: int = POOLING_KERNEL_SIZE,
    max_soft_tokens: int = DEFAULT_MAX_SOFT_TOKENS,
) -> PreprocessedEmbeddingImage:
    """Pure OpenCV/NumPy preprocessor matching official Gemma4ImageProcessor (zero PIL copy)."""
    if max_soft_tokens not in SUPPORTED_SOFT_TOKENS:
        raise ValueError(
            f"max_soft_tokens must be one of {sorted(SUPPORTED_SOFT_TOKENS)}, got {max_soft_tokens}"
        )
    image_bgr = as_contiguous_bgr_uint8(image, context="EmbeddingGemma2 vision")
    height, width = image_bgr.shape[:2]
    max_patches = max_soft_tokens * (pooling_kernel_size**2)

    target_height, target_width = get_aspect_ratio_preserving_size(
        height=height,
        width=width,
        patch_size=patch_size,
        max_patches=max_patches,
        pooling_kernel_size=pooling_kernel_size,
    )

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if target_height != height or target_width != width:
        image_rgb = cv2.resize(
            image_rgb,
            (target_width, target_height),
            interpolation=cv2.INTER_CUBIC,
        )

    # Gemma4 scales uint8 [0, 255] -> float32 [0, 1] with do_normalize=False.
    chw = np.transpose(image_rgb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))
    num_channels, h, w = chw.shape
    num_patches_h = h // patch_size
    num_patches_w = w // patch_size

    patches = (
        chw.reshape(num_channels, num_patches_h, patch_size, num_patches_w, patch_size)
        .transpose(1, 3, 2, 4, 0)
        .reshape(num_patches_h * num_patches_w, -1)
    )
    num_patches = patches.shape[0]
    num_soft_tokens = num_patches // (pooling_kernel_size**2)

    grid_x, grid_y = np.meshgrid(
        np.arange(num_patches_w, dtype=np.int64),
        np.arange(num_patches_h, dtype=np.int64),
        indexing="xy",
    )
    positions = np.stack([grid_x, grid_y], axis=-1).reshape(num_patches, 2)

    pad_len = max_patches - num_patches
    if pad_len > 0:
        patches = np.pad(patches, ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0)
        positions = np.pad(positions, ((0, pad_len), (0, 0)), mode="constant", constant_values=-1)

    return PreprocessedEmbeddingImage(
        pixel_values=np.ascontiguousarray(patches[np.newaxis, ...], dtype=np.float32),
        pixel_position_ids=np.ascontiguousarray(positions[np.newaxis, ...], dtype=np.int64),
        num_soft_tokens=int(num_soft_tokens),
    )


def build_image_prompt_ids(
    num_soft_tokens: int,
    tokens: EmbeddingGemma2SpecialTokens,
) -> tuple[np.ndarray, np.ndarray]:
    """Official Gemma 4 / EmbeddingGemma 2 image token sequence (no text task prefix)."""
    row = [
        tokens.bos_token_id,
        tokens.boi_token_id,
        *([tokens.image_token_id] * num_soft_tokens),
        tokens.eoi_token_id,
        tokens.eos_token_id,
    ]
    input_ids = np.ascontiguousarray([row], dtype=np.int64)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)
    return input_ids, attention_mask


def format_query_text(text: str, prefix: str) -> str:
    """Apply EmbeddingGemma 2 task instruction prefix to text queries (without double-prefixing)."""
    raw = str(text or "")
    if not prefix or raw.lstrip().startswith("task:"):
        return raw
    return f"{prefix}{raw}"


def truncate_token_ids(
    ids: list[int],
    *,
    max_length: int,
    eos_token_id: int = DEFAULT_EOS_TOKEN_ID,
) -> list[int]:
    """Truncate a token sequence to `max_length`, preserving a trailing EOS token when present."""
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")
    if len(ids) <= max_length:
        return list(ids)
    if max_length >= 2 and ids[-1] == eos_token_id:
        return [*ids[: max_length - 1], eos_token_id]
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
