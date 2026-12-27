from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from app.config import LOG_NAMESPACE

LOG = logging.getLogger(f"{LOG_NAMESPACE}.embeddinggemma")
ROPE_POS_2D_NAME = "_mt_ov_rope_pos_2d"


def _patch_rotary_embedding_graph(model: Any) -> bool:
    """
    Work around OpenVINO 2026.5 ONNX frontend mis-translation of com.microsoft::RotaryEmbedding
    when position_ids is a 1-element [0] start-offset constant.
    Replaces position_ids with a dynamic 2D Range(0, seq_len, 1) tensor of shape [1, seq_len].
    Idempotent and 100% compatible with both OpenVINO and ONNX Runtime.
    """
    import onnx

    rotary_nodes = [node for node in model.graph.node if node.op_type == "RotaryEmbedding"]
    if not rotary_nodes:
        return False
    if all(len(node.input) >= 2 and node.input[1] == ROPE_POS_2D_NAME for node in rotary_nodes):
        return False

    needs_patch = any(
        len(node.input) >= 2
        and node.input[1] != ROPE_POS_2D_NAME
        and (node.input[1].endswith("[0]") or "constants/INT64" in node.input[1])
        for node in rotary_nodes
    )
    if not needs_patch:
        return False

    existing_inits = {init.name for init in model.graph.initializer}
    if "_mt_ov_rope_c0" not in existing_inits:
        model.graph.initializer.append(
            onnx.helper.make_tensor("_mt_ov_rope_c0", onnx.TensorProto.INT64, [], [0])
        )
    if "_mt_ov_rope_c1" not in existing_inits:
        model.graph.initializer.append(
            onnx.helper.make_tensor("_mt_ov_rope_c1", onnx.TensorProto.INT64, [], [1])
        )
    if "_mt_ov_rope_axes0" not in existing_inits:
        model.graph.initializer.append(
            onnx.helper.make_tensor("_mt_ov_rope_axes0", onnx.TensorProto.INT64, [1], [0])
        )

    existing_outputs = {out for node in model.graph.node for out in node.output}
    if ROPE_POS_2D_NAME not in existing_outputs:
        helper_nodes = [
            onnx.helper.make_node("Shape", ["input_ids"], ["_mt_ov_rope_ids_shape"]),
            onnx.helper.make_node(
                "Gather",
                ["_mt_ov_rope_ids_shape", "_mt_ov_rope_c1"],
                ["_mt_ov_rope_seq_len"],
                axis=0,
            ),
            onnx.helper.make_node(
                "Range",
                ["_mt_ov_rope_c0", "_mt_ov_rope_seq_len", "_mt_ov_rope_c1"],
                ["_mt_ov_rope_pos_1d"],
            ),
            onnx.helper.make_node(
                "Unsqueeze",
                ["_mt_ov_rope_pos_1d", "_mt_ov_rope_axes0"],
                [ROPE_POS_2D_NAME],
            ),
        ]
        for idx, helper_node in enumerate(helper_nodes):
            model.graph.node.insert(idx, helper_node)

    for node in rotary_nodes:
        if len(node.input) >= 2:
            node.input[1] = ROPE_POS_2D_NAME
    return True


def patch_rotary_embedding_onnx_in_place(onnx_path: Path) -> bool:
    """Patch an ONNX graph in-place without modifying its external .onnx_data weights."""
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    if not _patch_rotary_embedding_graph(model):
        return False
    tmp_path = onnx_path.with_suffix(".onnx.tmp")
    try:
        onnx.save(model, str(tmp_path))
        os.replace(tmp_path, onnx_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return True


def ensure_rope_position_ids_patched(onnx_path: Path, cache_dir: Path | None = None) -> Path:
    """Return an OpenVINO-safe ONNX path with 2D RotaryEmbedding position_ids (zero-copy)."""
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    if not _patch_rotary_embedding_graph(model):
        return onnx_path

    sibling = onnx_path.with_name(f"{onnx_path.stem}.ov_rope_patched.onnx")
    try:
        tmp = sibling.with_suffix(".onnx.tmp")
        onnx.save(model, str(tmp))
        os.replace(tmp, sibling)
        LOG.info("Applied OpenVINO 2D RoPE position_ids patch -> %s", sibling)
        return sibling
    except OSError:
        if cache_dir is None:
            raise

    patched_dir = cache_dir / "patched_onnx"
    patched_dir.mkdir(parents=True, exist_ok=True)
    data_src = onnx_path.with_name(f"{onnx_path.name}_data")
    if data_src.is_file():
        data_dst = patched_dir / data_src.name
        if not data_dst.exists():
            os.symlink(data_src.resolve(), data_dst)
    cached_onnx = patched_dir / onnx_path.name
    tmp = cached_onnx.with_suffix(".onnx.tmp")
    onnx.save(model, str(tmp))
    os.replace(tmp, cached_onnx)
    LOG.info("Applied OpenVINO 2D RoPE position_ids patch (cache) -> %s", cached_onnx)
    return cached_onnx
