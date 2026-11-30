import argparse, gzip, hashlib, io, json, subprocess, tarfile, tempfile, time
from pathlib import Path
import boto3
from botocore.exceptions import ClientError
from promotion_pipeline import BUCKET, build_pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--custodio-run-id", required=True)
parser.add_argument("--curated-run-id", required=True)
parser.add_argument("--group", default="force2020-litofacies")
parser.add_argument("--no-start", action="store_true")
args = parser.parse_args()

session = boto3.Session(region_name="us-east-1")
s3, sm = session.client("s3"), session.client("sagemaker")
role = session.client("iam").get_role(RoleName="LabRole")["Role"]["Arn"]
here = Path(__file__).resolve().parent
model_code = here.parent / "model"
custodio_prefix = f"raw/custodio/run_id={args.custodio_run_id}"


def content_version():
    digest = hashlib.sha256()
    for p in sorted((here / "jobs").glob("*")) + sorted(here.glob("*.py")) + sorted(model_code.glob("*.py")):
        digest.update(p.name.encode() + p.read_bytes())
    commit = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], text=True, cwd=here).strip()
    return f"{commit}-{digest.hexdigest()[:12]}"


def deterministic_tar(path, members):
    # sin mtimes ni duenos: mismo contenido -> mismo SHA-256, que es la llave del registro idempotente
    with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as t:
        for src, arcname in members:
            data = Path(src).read_bytes()
            info = tarfile.TarInfo(arcname)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            t.addfile(info, io.BytesIO(data))


version = content_version()
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for name in ("cnn_s0.pt", "representacion.json"):
        s3.download_file(BUCKET, f"{custodio_prefix}/{name}", str(tmp / name))
    model_tar = tmp / "model.tar.gz"
    deterministic_tar(model_tar, [(tmp / "cnn_s0.pt", "cnn_s0.pt"), (tmp / "representacion.json", "representacion.json")]
                      + [(model_code / n, f"code/{n}") for n in ("inference.py", "litho_core.py", "features_core.py", "requirements.txt")])
    model_sha = hashlib.sha256(model_tar.read_bytes()).hexdigest()
    model_key = f"models/force2020/cnn_s0/{model_sha[:12]}/model.tar.gz"
    s3.upload_file(str(model_tar), BUCKET, model_key)
    source_tar = tmp / "sourcedir.tar.gz"
    with tarfile.open(source_tar, "w:gz") as t:
        for p in sorted((here / "jobs").glob("*")):
            t.add(p, p.name)
    code_prefix = f"ml-pipelines/force2020/code/{version}"
    s3.upload_file(str(source_tar), BUCKET, f"{code_prefix}/sourcedir.tar.gz")

try:
    sm.describe_model_package_group(ModelPackageGroupName=args.group)
except ClientError:
    sm.create_model_package_group(ModelPackageGroupName=args.group, ModelPackageGroupDescription="Litofacies FORCE 2020 (cnn_s0)")

pipeline = build_pipeline(role_arn=role, code_prefix=f"s3://{BUCKET}/{code_prefix}", promotion_code_version=version,
                          model_uri=f"s3://{BUCKET}/{model_key}", custodio_uri=f"s3://{BUCKET}/{custodio_prefix}/",
                          curated_uri=f"s3://{BUCKET}/curated/force2020/run_id={args.curated_run_id}/", group=args.group,
                          gates=json.loads(s3.get_object(Bucket=BUCKET, Key=f"{custodio_prefix}/compuerta.json")["Body"].read())["pliegue0"])
pipeline.upsert(role_arn=role, description="Promocion y despliegue batch de cnn_s0 (sin endpoint)")
print("pipeline:", pipeline.name, "| version:", version, "| model.tar.gz:", model_sha)
if args.no_start:
    raise SystemExit
execution = pipeline.start()
arn = execution.arn
print("ejecucion:", arn.rsplit("/", 1)[1])
while (status := sm.describe_pipeline_execution(PipelineExecutionArn=arn)["PipelineExecutionStatus"]) == "Executing":
    time.sleep(30)
print("estado:", status)
for step in sorted(sm.list_pipeline_execution_steps(PipelineExecutionArn=arn)["PipelineExecutionSteps"], key=lambda s: s["StartTime"]):
    print(f"  {step['StepName']:36s} {step['StepStatus']:10s} {step.get('FailureReason', '')[:200]}")
