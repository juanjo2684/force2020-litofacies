import boto3
from botocore.exceptions import ClientError

session = boto3.Session()
region = session.region_name
account = session.client("sts").get_caller_identity()


def probe(name, call):
    try:
        out = call()
        print(f"{name:28s} ok   {out if out is not None else ''}")
    except ClientError as e:
        print(f"{name:28s} NO   {e.response['Error']['Code']}")


print("cuenta:", account["Account"], "| identidad:", account["Arn"], "| region:", region)
probe("iam LabRole", lambda: session.client("iam").get_role(RoleName="LabRole")["Role"]["Arn"])
probe("budgets", lambda: len(session.client("budgets").describe_budgets(AccountId=account["Account"]).get("Budgets", [])))
probe("s3 buckets", lambda: [b["Name"] for b in session.client("s3").list_buckets()["Buckets"]])
probe("glue jobs", lambda: len(session.client("glue").get_jobs()["Jobs"]))
probe("step functions", lambda: len(session.client("stepfunctions").list_state_machines()["stateMachines"]))
probe("sagemaker pipelines", lambda: len(session.client("sagemaker").list_pipelines()["PipelineSummaries"]))
probe("sagemaker model registry", lambda: len(session.client("sagemaker").list_model_package_groups()["ModelPackageGroupSummaryList"]))


def sagemaker_quotas():
    sq = session.client("service-quotas")
    wanted = ("ml.m5.large", "ml.m5.xlarge", "ml.g4dn.xlarge", "ml.g5.xlarge")
    found = {}
    for page in sq.get_paginator("list_service_quotas").paginate(ServiceCode="sagemaker"):
        for q in page["Quotas"]:
            name = q["QuotaName"]
            if any(w in name for w in wanted) and ("training job" in name or "transform job" in name or "processing job" in name):
                found[name] = q["Value"]
    return found


try:
    quotas = sagemaker_quotas()
    for name, value in sorted(quotas.items()):
        print(f"  cuota  {value:4.0f}  {name}")
    print("cuotas listadas:", len(quotas))
except ClientError as e:
    print("service-quotas               NO  ", e.response["Error"]["Code"])
