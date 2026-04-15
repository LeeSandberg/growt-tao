"""TAO Toolkit REST API client."""

import time
import logging
from typing import Optional
import requests

logger = logging.getLogger("growt_tao")


class TaoClient:
    def __init__(self, tao_url: str):
        self.tao_url = tao_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers["Content-Type"] = "application/json"

    def train(self, model_config: dict) -> str:
        resp = self.session.post(f"{self.tao_url}/api/v1/train", json=model_config, timeout=30)
        resp.raise_for_status()
        return resp.json()["job_id"]

    def get_job_status(self, job_id: str) -> dict:
        resp = self.session.get(f"{self.tao_url}/api/v1/jobs/{job_id}", timeout=30)
        resp.raise_for_status()
        return resp.json()

    def wait_for_completion(self, job_id: str, poll_interval: int = 30, timeout: int = 7200) -> dict:
        start = time.time()
        while time.time() - start < timeout:
            status = self.get_job_status(job_id)
            if status.get("status") in ("completed", "failed", "cancelled"):
                return status
            logger.info(f"[TAO] Job {job_id}: {status.get('status', 'unknown')}...")
            time.sleep(poll_interval)
        raise TimeoutError(f"TAO job {job_id} did not complete within {timeout}s")

    def export(self, job_id: str, export_config: Optional[dict] = None) -> dict:
        payload = export_config or {}
        payload["job_id"] = job_id
        resp = self.session.post(f"{self.tao_url}/api/v1/export", json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()

    def download_model(self, job_id: str, output_path: str) -> str:
        resp = self.session.get(f"{self.tao_url}/api/v1/jobs/{job_id}/model", stream=True, timeout=300)
        resp.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        return output_path
