import datetime, json, subprocess, sys, time
import boto3

BUCKET = "force2020-litofacies-637423617828"
RAW_RUN_ID, CUSTODIO_RUN_ID = sys.argv[1], sys.argv[2]
session = boto3.Session(region_name="us-east-1")
s3, glue, sfn = session.client("s3"), session.client("glue"), session.client("stepfunctions")
role = session.client("iam").get_role(RoleName="LabRole")["Role"]["Arn"]
commit = subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], text=True).strip()
code = f"code/glue/{commit}"
for local, key in (("glue/curated_job.py", "curated_job.py"), ("glue/features_job.py", "features_job.py"), ("model/features_core.py", "features_core.py")):
    s3.upload_file(local, BUCKET, f"{code}/{key}")

for name, script, extra in (("force2020-curated", "curated_job.py", None), ("force2020-features", "features_job.py", "features_core.py")):
    job = {"Role": role, "Command": {"Name": "pythonshell", "PythonVersion": "3.9", "ScriptLocation": f"s3://{BUCKET}/{code}/{script}"},
           "DefaultArguments": {"library-set": "analytics", **({"--extra-py-files": f"s3://{BUCKET}/{code}/{extra}"} if extra else {})},
           "MaxCapacity": 1.0, "GlueVersion": "3.0", "Timeout": 30, "Tags": {"proyecto": "force2020-litofacies"}}
    try:
        glue.get_job(JobName=name)
        job.pop("Tags")
        glue.update_job(JobName=name, JobUpdate=job)
    except glue.exceptions.EntityNotFoundException:
        glue.create_job(Name=name, **job)

asl = open("stepfunctions/force2020_data_pipeline.asl.json").read()
machines = {m["name"]: m["stateMachineArn"] for m in sfn.list_state_machines()["stateMachines"]}
if "force2020-data-pipeline" in machines:
    arn = machines["force2020-data-pipeline"]
    sfn.update_state_machine(stateMachineArn=arn, definition=asl, roleArn=role)
else:
    arn = sfn.create_state_machine(name="force2020-data-pipeline", definition=asl, roleArn=role)["stateMachineArn"]

stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
payload = {"bucket": BUCKET, "raw_run_id": RAW_RUN_ID, "custodio_run_id": CUSTODIO_RUN_ID,
           "curated_run_id": f"curated-{stamp}", "features_run_id": f"features-{stamp}"}
execution = sfn.start_execution(stateMachineArn=arn, name=f"force2020-{stamp}", input=json.dumps(payload))["executionArn"]
print("codigo:", commit, "| ejecucion:", execution.rsplit(":", 1)[1])
while (status := sfn.describe_execution(executionArn=execution)["status"]) == "RUNNING":
    time.sleep(20)
print("estado Step Functions:", status)
for layer, run in (("curated", payload["curated_run_id"]), ("features", payload["features_run_id"])):
    try:
        q = json.loads(s3.get_object(Bucket=BUCKET, Key=f"_quality/{layer}/run_id={run}/quality.json")["Body"].read())
        print(layer, run, q["estado"], q["bloqueantes"], {k: v for k, v in q.items() if k == "subtramos"})
    except s3.exceptions.NoSuchKey:
        print(layer, run, "sin reporte de calidad")
