# growt-tao

**Growt audit integration for [NVIDIA TAO Toolkit](https://developer.nvidia.com/tao-toolkit) pipelines** — validate before you ship.

[![License: MPL-2.0](https://img.shields.io/badge/License-MPL_2.0-brightgreen.svg)](https://opensource.org/licenses/MPL-2.0)

> "TAO trains. Growt validates before you deploy."

## What is this?

Orchestrator that wraps TAO training with Growt structural auditing. After training completes, automatically downloads the ONNX model, extracts features, and audits before allowing export.

## Install

```bash
pip install growt-tao
# With ONNX feature extraction:
pip install growt-tao[onnx]
```

## Quick Start

```python
from growt_tao import TaoGrowtOrchestrator

orch = TaoGrowtOrchestrator(
    tao_url="http://localhost:8000",
    growt_url="http://your-growt-api:8000",
    growt_api_key="your-key",
)

job_id, audit, metrics = orch.train_and_audit(
    model_config={"model": "classification", ...},
    calibration_data=np.load("calib.npy"),
    calibration_labels=[0, 1, 2, ...],
)

if audit.safe_to_deploy:
    orch.export_if_safe(job_id, audit)
```

## Features

- Auto-downloads TAO model checkpoint as ONNX
- Extracts features via onnxruntime (no TAO dependency for extraction)
- Knows TAO architectures: DetectNet, Classification, EfficientDet, YOLOv4, SegFormer, UNet
- WandB integration for logging audit results

## License

[MPL-2.0](LICENSE)

## Status & Contributing

This is an early release to get the integration started. The code works but is not battle-tested in production yet. We welcome contributions:

- Bug fixes and improvements — PRs welcome
- New features and endpoint integrations
- Better error handling and edge cases
- Documentation improvements
- Test coverage

Open an issue or submit a PR on GitHub. All contributions must be compatible with the MPL-2.0 license.


## Related

- [Documentation](https://transferoracle.ai/growt/docs) — API reference, all plugins, tiers
- [growt-client](https://github.com/LeeSandberg/growt-client) — Python client (shared by all plugins)
- [growt-modelopt](https://github.com/LeeSandberg/growt-modelopt) — NVIDIA ModelOpt
- [growt-quark](https://github.com/LeeSandberg/growt-quark) — AMD Quark
- [growt-nemo](https://github.com/LeeSandberg/growt-nemo) — NeMo / PyTorch Lightning
- [growt-vllm](https://github.com/LeeSandberg/growt-vllm) — vLLM (NVIDIA + AMD)
- [growt-triton](https://github.com/LeeSandberg/growt-triton) — Triton Inference Server
- [growt-trt-validator](https://github.com/LeeSandberg/growt-trt-validator) — TensorRT validator
- [growt-tao](https://github.com/LeeSandberg/growt-tao) — TAO Toolkit
- [mlflow-growt](https://github.com/LeeSandberg/mlflow-growt) — MLflow evaluator + Model Registry gate
- [growt-huggingface](https://github.com/LeeSandberg/growt-huggingface) — HuggingFace TrainerCallback + Model Card
- [growt-wandb](https://github.com/LeeSandberg/growt-wandb) — W&B callback, artifact metadata, registry gate

