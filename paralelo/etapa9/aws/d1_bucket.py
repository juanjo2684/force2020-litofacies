import sys
import boto3
from botocore.exceptions import ClientError

BUCKET = "force2020-litofacies-637423617828"
EMAIL = sys.argv[1] if len(sys.argv) > 1 else None

session = boto3.Session(region_name="us-east-1")
s3 = session.client("s3")
account = session.client("sts").get_caller_identity()["Account"]
assert BUCKET.endswith(account), "el bucket no corresponde a esta cuenta"

existing = [b["Name"] for b in s3.list_buckets()["Buckets"]]
if BUCKET not in existing:
    s3.create_bucket(Bucket=BUCKET)
s3.put_public_access_block(Bucket=BUCKET, PublicAccessBlockConfiguration={
    "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
s3.put_bucket_versioning(Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"})
s3.put_bucket_encryption(Bucket=BUCKET, ServerSideEncryptionConfiguration={
    "Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]})
s3.put_bucket_tagging(Bucket=BUCKET, Tagging={"TagSet": [
    {"Key": "proyecto", "Value": "force2020-litofacies"}, {"Key": "etapa", "Value": "9"}]})

print("bucket:", BUCKET,
      "| versionado:", s3.get_bucket_versioning(Bucket=BUCKET).get("Status"),
      "| acceso publico bloqueado:", all(s3.get_public_access_block(Bucket=BUCKET)["PublicAccessBlockConfiguration"].values()),
      "| cifrado:", s3.get_bucket_encryption(Bucket=BUCKET)["ServerSideEncryptionConfiguration"]["Rules"][0]
      ["ApplyServerSideEncryptionByDefault"]["SSEAlgorithm"])

if EMAIL:
    budgets = session.client("budgets")
    notify = [{"Notification": {"NotificationType": "ACTUAL", "ComparisonOperator": "GREATER_THAN",
                                "Threshold": t, "ThresholdType": "PERCENTAGE"},
               "Subscribers": [{"SubscriptionType": "EMAIL", "Address": EMAIL}]} for t in (50.0, 80.0)]
    try:
        budgets.create_budget(AccountId=account, Budget={
            "BudgetName": "force2020-etapa9", "BudgetLimit": {"Amount": "20", "Unit": "USD"},
            "TimeUnit": "MONTHLY", "BudgetType": "COST"}, NotificationsWithSubscribers=notify)
        print("presupuesto: creado (USD 20, avisos al 50% y 80%)")
    except ClientError as e:
        # el Learner Lab puede negar Budgets; no bloquea el resto
        print("presupuesto: no creado,", e.response["Error"]["Code"])
