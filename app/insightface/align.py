from __future__ import annotations

from typing import Any, cast

import cv2
import numpy as np

from app.image_io import as_contiguous_bgr_uint8

_ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def estimate_similarity_transform(src: Any, dst: Any) -> np.ndarray:
    """Umeyama 2D similarity transform (replaces deprecated skimage SimilarityTransform.estimate)."""
    src_points = np.asarray(src, dtype=np.float64)
    dst_points = np.asarray(dst, dtype=np.float64)
    if src_points.shape != dst_points.shape or src_points.ndim != 2 or src_points.shape[1] != 2:
        raise ValueError(
            f"InsightFace alignment expects matching 2D landmarks, got src={src_points.shape}, dst={dst_points.shape}"
        )
    point_count = src_points.shape[0]
    if point_count < 2:
        raise ValueError(f"InsightFace alignment requires at least 2 points, got {point_count}")

    src_mean = src_points.mean(axis=0)
    dst_mean = dst_points.mean(axis=0)
    src_demean = src_points - src_mean
    dst_demean = dst_points - dst_mean

    covariance = dst_demean.T @ src_demean / float(point_count)
    diagonal = np.ones((2,), dtype=np.float64)
    if np.linalg.det(covariance) < 0:
        diagonal[1] = -1.0

    u_mat, singular_values, vh_mat = np.linalg.svd(covariance)
    rank = int(np.linalg.matrix_rank(covariance))
    if rank == 0:
        raise RuntimeError("InsightFace alignment landmarks are ill-conditioned.")

    if rank == 1:
        if np.linalg.det(u_mat) * np.linalg.det(vh_mat) > 0:
            rotation = u_mat @ vh_mat
        else:
            last_val = diagonal[1]
            diagonal[1] = -1.0
            rotation = u_mat @ np.diag(diagonal) @ vh_mat
            diagonal[1] = last_val
    else:
        rotation = u_mat @ np.diag(diagonal) @ vh_mat

    src_variance = float(src_demean.var(axis=0).sum())
    if src_variance <= 0.0:
        raise RuntimeError("InsightFace alignment source landmarks have zero variance.")
    scale = float(singular_values @ diagonal) / src_variance

    transform = np.eye(3, dtype=np.float64)
    transform[:2, :2] = rotation
    transform[:2, 2] = dst_mean - scale * (rotation @ src_mean.T)
    transform[:2, :2] *= scale
    if np.isnan(transform).any():
        raise RuntimeError("InsightFace alignment similarity transform contains NaN.")
    return transform[:2, :].astype(np.float32, copy=False)


def estimate_norm_matrix(landmark: Any, image_size: int) -> np.ndarray:
    landmark_arr = np.asarray(landmark, dtype=np.float32)
    if landmark_arr.shape != (5, 2):
        raise ValueError(f"InsightFace alignment expects 5 landmarks, got {landmark_arr.shape}")
    if image_size % 112 == 0:
        ratio = float(image_size) / 112.0
        diff_x = 0.0
    elif image_size % 128 == 0:
        ratio = float(image_size) / 128.0
        diff_x = 8.0 * ratio
    else:
        raise ValueError(f"image_size must be divisible by 112 or 128, got {image_size}")

    destination = _ARCFACE_TEMPLATE.copy() * ratio
    destination[:, 0] += diff_x
    return estimate_similarity_transform(landmark_arr, destination)


def align_face_bgr(image_bgr: np.ndarray, landmark: np.ndarray, image_size: int) -> np.ndarray:
    matrix = estimate_norm_matrix(landmark, int(image_size))
    source = as_contiguous_bgr_uint8(image_bgr, context="InsightFace alignment")
    aligned = cv2.warpAffine(
        source,
        cast(Any, matrix),
        (int(image_size), int(image_size)),
        flags=cv2.INTER_LINEAR,
        borderValue=0.0,
    )
    return as_contiguous_bgr_uint8(aligned, context="InsightFace alignment")
