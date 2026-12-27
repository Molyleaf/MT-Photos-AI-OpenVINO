from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.embeddinggemma.rope_patch import patch_rotary_embedding_onnx_in_place  # noqa: E402

HF_REPO_ID = "onnx-community/embeddinggemma-2-ONNX"
DEFAULT_HF_CACHE = PROJECT_ROOT / "cache" / "huggingface"
DEFAULT_TARGET_DIR = PROJECT_ROOT / "models" / "embeddinggemma-2" / "onnx"

REQUIRED_FILES: tuple[tuple[str, str], ...] = (
    ("onnx/vision_encoder_quantized.onnx", "vision_encoder_quantized.onnx"),
    ("onnx/vision_encoder_quantized.onnx_data", "vision_encoder_quantized.onnx_data"),
    ("onnx/model_quantized.onnx", "model_quantized.onnx"),
    ("onnx/model_quantized.onnx_data", "model_quantized.onnx_data"),
    ("config.json", "config.json"),
    ("tokenizer.json", "tokenizer.json"),
)


def _find_cached_snapshot(cache_dir: Path) -> Path | None:
    snapshots_root = cache_dir / "models--onnx-community--embeddinggemma-2-ONNX" / "snapshots"
    if not snapshots_root.is_dir():
        return None
    for candidate in sorted(snapshots_root.iterdir(), reverse=True):
        if candidate.is_dir() and all((candidate / src_rel).is_file() for src_rel, _ in REQUIRED_FILES):
            return candidate
    return None


def _resolve_source_snapshot(cache_dir: Path, allow_download: bool) -> Path:
    cached = _find_cached_snapshot(cache_dir)
    if cached is not None:
        return cached
    if not allow_download:
        raise FileNotFoundError(
            f"Cached snapshot for {HF_REPO_ID} not found under {cache_dir} "
            "(rerun without --offline to download)."
        )
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            HF_REPO_ID,
            cache_dir=str(cache_dir),
            allow_patterns=[src_rel for src_rel, _ in REQUIRED_FILES],
        )
    )


def prepare_embeddinggemma2_onnx(
    *,
    target_dir: Path = DEFAULT_TARGET_DIR,
    cache_dir: Path = DEFAULT_HF_CACHE,
    allow_download: bool = True,
) -> Path:
    source_snapshot = _resolve_source_snapshot(cache_dir, allow_download=allow_download)
    target_dir.mkdir(parents=True, exist_ok=True)

    for src_rel, dst_name in REQUIRED_FILES:
        src_path = source_snapshot / src_rel
        dst_path = target_dir / dst_name
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing expected source file: {src_path}")
        if (
            dst_path.is_file()
            and dst_name.endswith(".onnx_data")
            and dst_path.stat().st_size == src_path.stat().st_size
        ):
            print(f"[skip] {dst_name} ({dst_path.stat().st_size / 1e6:.1f} MB)")
            continue
        shutil.copy2(src_path, dst_path)
        print(f"[copy] {dst_name} ({dst_path.stat().st_size / 1e6:.1f} MB)")

    patched = patch_rotary_embedding_onnx_in_place(target_dir / "model_quantized.onnx")
    status = "patched RotaryEmbedding position_ids -> 2D Range" if patched else "already patched"
    print(f"[rope] model_quantized.onnx: {status}")
    return target_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage minimal INT8 EmbeddingGemma 2 ONNX files and apply OpenVINO 2D RoPE fix."
    )
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_HF_CACHE)
    parser.add_argument("--offline", action="store_true", help="Do not download from Hugging Face.")
    args = parser.parse_args()

    out_dir = prepare_embeddinggemma2_onnx(
        target_dir=args.target_dir,
        cache_dir=args.cache_dir,
        allow_download=not args.offline,
    )
    print(f"Prepared EmbeddingGemma 2 INT8 ONNX assets in: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
