"""Orchestrator: TAO training + Growt audit gate with auto ONNX feature extraction."""

from __future__ import annotations

import logging
import tempfile
from typing import Optional

import numpy as np

from growt_client import GrowtClient, AuditResult, MetricsResult, format_audit_report
from growt_tao.tao_client import TaoClient

logger = logging.getLogger("growt_tao")


class TaoGrowtOrchestrator:
    """Train with TAO, audit with Growt, export only if safe."""

    def __init__(
        self,
        tao_url: str,
        growt_url: str = "https://api.transferoracle.ai",
        growt_api_key: Optional[str] = None,
        fail_on_red_flag: bool = True,
        architecture: Optional[str] = None,
    ) -> None:
        self.tao = TaoClient(tao_url)
        self.growt = GrowtClient(api_url=growt_url, api_key=growt_api_key)
        self.fail_on_red_flag = fail_on_red_flag
        self.architecture = architecture

    def train_and_audit(
        self,
        model_config: dict,
        calibration_data: Optional[np.ndarray] = None,
        calibration_labels: Optional[list] = None,
        # Legacy: pre-extracted features (still supported)
        train_features: Optional[list[list[float]]] = None,
        train_labels: Optional[list[int | str]] = None,
        deploy_features: Optional[list[list[float]]] = None,
        deploy_labels: Optional[list[int | str]] = None,
    ) -> tuple[str, AuditResult, Optional[MetricsResult]]:
        """Train with TAO, then audit with Growt before allowing export."""

        # 1. Start TAO training
        logger.info("[TAO] Starting training job...")
        job_id = self.tao.train(model_config)
        logger.info("[TAO] Job started: %s", job_id)

        # 2. Wait for completion
        result = self.tao.wait_for_completion(job_id)
        if result.get("status") != "completed":
            raise RuntimeError(f"TAO training failed: {result}")
        logger.info("[TAO] Training complete: %s", job_id)

        # 3. Extract features if not pre-provided
        if train_features is None and calibration_data is not None:
            logger.info("[Growt] Downloading model and extracting features...")
            train_features, train_labels, deploy_features, deploy_labels = (
                self._extract_from_checkpoint(job_id, calibration_data, calibration_labels)
            )
        elif train_features is None:
            raise ValueError(
                "Provide either calibration_data (numpy) for auto-extraction "
                "or pre-extracted train_features/deploy_features."
            )

        # 4. Run Growt audit
        logger.info("[Growt] Running transfer audit...")
        audit = self.growt.audit_transfer(
            features_train=train_features,
            labels_train=train_labels,
            features_deploy=deploy_features or train_features,
            labels_deploy=deploy_labels,
        )

        # 5. Get metrics (SQNR etc) if we have paired data
        metrics = None
        if deploy_features and len(train_features) == len(deploy_features):
            metrics = self.growt.metrics_compare(
                features_reference=train_features,
                features_compare=deploy_features,
            )

        # 6. Print rich report
        print(format_audit_report(audit, metrics, title=f"TAO Job {job_id} Audit"))

        if self.fail_on_red_flag and audit.diagnosis == "RED_FLAG":
            logger.error("[Growt] Model BLOCKED — RED_FLAG. Not exporting.")
            raise RuntimeError(
                f"[Growt] TAO model {job_id} flagged as RED_FLAG — unsafe to deploy.\n"
                f"{audit.report}"
            )

        return job_id, audit, metrics

    def export_if_safe(self, job_id: str, audit: AuditResult) -> Optional[dict]:
        """Export model only if Growt audit says SAFE."""
        if audit.safe_to_deploy:
            logger.info("[TAO] Exporting model %s...", job_id)
            return self.tao.export(job_id)
        logger.warning("[TAO] Export blocked — diagnosis: %s", audit.diagnosis)
        return None

    def _extract_from_checkpoint(
        self,
        job_id: str,
        calibration_data: np.ndarray,
        calibration_labels: Optional[list],
    ) -> tuple[list, list, list, Optional[list]]:
        """Download TAO model as ONNX and extract features."""
        from growt_tao.onnx_extractor import extract_features_onnx

        onnx_path = tempfile.mktemp(suffix=".onnx")
        self.tao.download_model(job_id, onnx_path)

        features = extract_features_onnx(
            onnx_path,
            calibration_data,
            architecture=self.architecture,
        )

        labels = calibration_labels or list(range(len(features)))
        return features.tolist(), labels, features.tolist(), labels
