"""Example: Train DetectNet v2 with TAO, audit with Growt before export."""

from growt_tao import TaoGrowtOrchestrator

orchestrator = TaoGrowtOrchestrator(
    tao_url="http://localhost:8000",
    growt_url="https://api.transferoracle.ai",
    fail_on_red_flag=True,
)

# model_config = {
#     "model": "detectnet_v2",
#     "backbone": "resnet18",
#     "dataset": "my_dataset",
#     "epochs": 80,
# }

# Provide pre-extracted features for Growt audit
# train_features = [...]  # From training set
# train_labels = [...]
# deploy_features = [...]  # From deployment/test set

# job_id, audit = orchestrator.train_and_audit(
#     model_config=model_config,
#     train_features=train_features,
#     train_labels=train_labels,
#     deploy_features=deploy_features,
# )
# print(f"Job: {job_id}, Diagnosis: {audit.diagnosis}")
# orchestrator.export_if_safe(job_id, audit)
