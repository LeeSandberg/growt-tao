"""WandB integration for logging Growt audit results."""

from __future__ import annotations

from typing import Optional

from growt_client import AuditResult

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


def log_audit_to_wandb(
    audit_result: AuditResult,
    run: Optional["wandb.Run"] = None,
    prefix: str = "growt",
) -> None:
    """Log Growt audit results to an active WandB run."""
    if not HAS_WANDB:
        raise ImportError("wandb is required: pip install wandb")

    run = run or wandb.run
    if run is None:
        raise RuntimeError("No active WandB run. Call wandb.init() first.")

    run.log({
        f"{prefix}/safe_to_deploy": 1.0 if audit_result.safe_to_deploy else 0.0,
        f"{prefix}/diagnosis": audit_result.diagnosis,
        f"{prefix}/transfer_oracle": audit_result.transfer_oracle or 0.0,
        f"{prefix}/coverage_pct": audit_result.coverage_pct or 0.0,
        f"{prefix}/n_flagged_samples": audit_result.n_flagged_samples,
    })

    if audit_result.report:
        run.log({f"{prefix}/report": wandb.Html(f"<pre>{audit_result.report}</pre>")})
