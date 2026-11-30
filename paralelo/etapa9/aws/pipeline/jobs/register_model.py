import argparse, json, time
from pathlib import Path
import boto3

IN = Path("/opt/ml/processing/input")
OUT = Path("/opt/ml/processing/output")
# CreateModelPackage acepta menos campos que CreateModel (patron del Lab 2)
# los valores de CustomerMetadataProperties no admiten parentesis ni comas
PACKAGE_CONTAINER_FIELDS = {"Image", "ModelDataUrl", "Environment"}

parser = argparse.ArgumentParser()
actions = parser.add_subparsers(dest="action", required=True)
reg = actions.add_parser("register")
reg.add_argument("--region", required=True)
reg.add_argument("--candidate-model-name", required=True)
reg.add_argument("--model-package-group", required=True)
reg.add_argument("--evaluation-uri", required=True)
reg.add_argument("--promotion-code-version", required=True)
reg.add_argument("--pipeline-execution-id", required=True)
app = actions.add_parser("approve")
app.add_argument("--region", required=True)
args = parser.parse_args()
sm = boto3.client("sagemaker", region_name=args.region)


def read_json(root, name):
    files = sorted(Path(root).rglob(name))
    assert len(files) == 1, f"{name} falta o es ambiguo"
    return json.loads(files[0].read_text())


def wait_completed(arn):
    for _ in range(120):
        d = sm.describe_model_package(ModelPackageName=arn)
        if d["ModelPackageStatus"] == "Completed":
            return d
        if d["ModelPackageStatus"] == "Failed":
            raise RuntimeError(d.get("ModelPackageStatusDetails"))
        time.sleep(5)
    raise TimeoutError(arn)


def find_existing(group, artifact_sha, code_version):
    for page in sm.get_paginator("list_model_packages").paginate(ModelPackageGroupName=group):
        for s in page.get("ModelPackageSummaryList", []):
            d = sm.describe_model_package(ModelPackageName=s["ModelPackageArn"])
            meta = d.get("CustomerMetadataProperties", {})
            if meta.get("artifact_sha256") == artifact_sha and meta.get("promotion_code_version") == code_version \
                    and d.get("ModelApprovalStatus") != "Rejected":
                return d
    return None


if args.action == "register":
    contract = read_json(IN / "contract", "artifact_validation.json")
    existing = find_existing(args.model_package_group, contract["artifact_sha256"], args.promotion_code_version)
    if existing:
        arn, action = existing["ModelPackageArn"], "reused"
    else:
        container = {k: v for k, v in sm.describe_model(ModelName=args.candidate_model_name)["PrimaryContainer"].items()
                     if k in PACKAGE_CONTAINER_FIELDS}
        arn = sm.create_model_package(
            ModelPackageGroupName=args.model_package_group,
            ModelPackageDescription="cnn_s0 (FORCE 2020): validado por Batch Transform; se aprueba despues de publicar",
            InferenceSpecification={"Containers": [container], "SupportedContentTypes": ["application/x-parquet"],
                                    "SupportedResponseMIMETypes": ["application/x-parquet"],
                                    "SupportedTransformInstanceTypes": ["ml.m5.large"]},
            ModelApprovalStatus="PendingManualApproval",
            ModelMetrics={"ModelQuality": {"Statistics": {"ContentType": "application/json", "S3Uri": args.evaluation_uri}}},
            CustomerMetadataProperties={
                "artifact_sha256": contract["artifact_sha256"], "model_version": contract["model_version"],
                "score_pozo_pliegue0": f"{contract['score_pozo_pliegue0']:.6f}", "promotion_code_version": args.promotion_code_version,
                "pipeline_execution_id": args.pipeline_execution_id, "evaluacion_prueba": "registro_prueba.json 28a2c732 Colab sesion 35"},
        )["ModelPackageArn"]
        action = "created"
    d = wait_completed(arn)
    result = {"status": "passed", "action": action, "model_package_arn": arn, "approval_status": d["ModelApprovalStatus"],
              "artifact_sha256": contract["artifact_sha256"]}
    name = "registration.json"
else:
    reg_info = read_json(IN / "registration", "registration.json")
    d = wait_completed(reg_info["model_package_arn"])
    if d["ModelApprovalStatus"] == "PendingManualApproval":
        sm.update_model_package(ModelPackageArn=reg_info["model_package_arn"], ModelApprovalStatus="Approved",
                                ApprovalDescription="Batch Transform validado y predicciones publicadas")
    result = {"status": "passed", "model_package_arn": reg_info["model_package_arn"], "approval_status": "Approved"}
    name = "approval.json"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / name).write_text(json.dumps(result, indent=2))
print(result)
