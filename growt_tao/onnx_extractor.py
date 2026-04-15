"""Extract features from TAO-exported ONNX models via onnxruntime."""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("growt_tao")

# Known TAO architectures and typical feature layer output names
TAO_ARCHITECTURE_LAYERS: dict[str, str] = {
    "detectnet_v2": "base_model/output_cov/Sigmoid:0",
    "classification": "flatten_1/Reshape:0",
    "efficientdet": "backbone/output:0",
    "yolov4": "feature_map/concat:0",
    "segformer": "decode_head/linear_fuse/Reshape:0",
    "unet": "encoder/block4/output:0",
}


def extract_features_onnx(
    onnx_path: str,
    input_data: np.ndarray,
    feature_layer: Optional[str] = None,
    architecture: Optional[str] = None,
    batch_size: int = 32,
) -> np.ndarray:
    """Load ONNX model and extract intermediate features.

    Args:
        onnx_path: Path to the exported ONNX model.
        input_data: Input array of shape ``(N, C, H, W)`` or ``(N, D)``.
        feature_layer: Name of the output node to extract from.
            If ``None``, auto-detects based on ``architecture`` or graph inspection.
        architecture: TAO model type hint (e.g. ``"classification"``).
        batch_size: Batch size for inference.

    Returns:
        Feature array of shape ``(N, D)`` — flattened if needed.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError(
            "onnxruntime is required for ONNX feature extraction. "
            "Install with: pip install onnxruntime"
        )

    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name

    # Resolve feature layer
    if feature_layer is None:
        feature_layer = _resolve_feature_layer(session, architecture)

    logger.info("Extracting features from layer: %s", feature_layer)

    # Check if the requested output exists in the model
    output_names = [o.name for o in session.get_outputs()]
    if feature_layer not in output_names:
        logger.warning(
            "Layer '%s' not in model outputs %s. Using last output instead.",
            feature_layer, output_names,
        )
        feature_layer = output_names[-1]

    # Run inference in batches
    all_features: list[np.ndarray] = []
    n_samples = input_data.shape[0]

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch = input_data[start:end]

        outputs = session.run([feature_layer], {input_name: batch.astype(np.float32)})
        features = outputs[0]

        # Flatten spatial dims if 4D (N, C, H, W) → (N, C*H*W) or global avg pool → (N, C)
        if features.ndim == 4:
            features = features.mean(axis=(2, 3))  # Global average pooling
        elif features.ndim == 3:
            features = features.mean(axis=2)

        all_features.append(features)

    result = np.concatenate(all_features, axis=0)
    logger.info("Extracted features: shape=%s", result.shape)
    return result


def _resolve_feature_layer(
    session: "ort.InferenceSession",
    architecture: Optional[str],
) -> str:
    """Auto-detect the best feature layer for extraction."""

    # Try architecture-specific mapping
    if architecture and architecture.lower() in TAO_ARCHITECTURE_LAYERS:
        return TAO_ARCHITECTURE_LAYERS[architecture.lower()]

    # Fall back to last output (usually the classification/detection head)
    outputs = session.get_outputs()
    if len(outputs) >= 2:
        # Prefer second-to-last (penultimate) output if available
        return outputs[-2].name
    return outputs[-1].name
