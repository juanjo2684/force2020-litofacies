import boto3

session = boto3.Session(region_name="us-east-1")
sm, glue, sfn, s3 = session.client("sagemaker"), session.client("glue"), session.client("stepfunctions"), session.client("s3")
BUCKET = "force2020-litofacies-637423617828"

# lo que cobra mientras exista o este corriendo
costly = {
    "endpoints": [e["EndpointName"] for e in sm.list_endpoints()["Endpoints"]],
    "notebooks": [n["NotebookInstanceName"] for n in sm.list_notebook_instances()["NotebookInstances"] if n["NotebookInstanceStatus"] != "Stopped"],
    "processing_en_curso": [j["ProcessingJobName"] for j in sm.list_processing_jobs(StatusEquals="InProgress")["ProcessingJobSummaries"]],
    "transform_en_curso": [j["TransformJobName"] for j in sm.list_transform_jobs(StatusEquals="InProgress")["TransformJobSummaries"]],
    "training_en_curso": [j["TrainingJobName"] for j in sm.list_training_jobs(StatusEquals="InProgress")["TrainingJobSummaries"]],
    "glue_en_curso": [f"{j}:{r['Id']}" for j in ("force2020-curated", "force2020-features")
                      for r in glue.get_job_runs(JobName=j)["JobRuns"] if r["JobRunState"] == "RUNNING"],
}
# lo que existe pero no cobra por existir (o casi nada: S3)
idle = {
    "bucket": BUCKET,
    "objetos_s3": sum(p.get("KeyCount", 0) for p in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET)),
    "glue_jobs": [j["Name"] for j in glue.get_jobs()["Jobs"]],
    "state_machines": [m["name"] for m in sfn.list_state_machines()["stateMachines"]],
    "pipelines": [p["PipelineName"] for p in sm.list_pipelines()["PipelineSummaries"]],
    "modelos_sagemaker": [m["ModelName"] for m in sm.list_models(MaxResults=50)["Models"]],
    "grupos_registry": [g["ModelPackageGroupName"] for g in sm.list_model_package_groups()["ModelPackageGroupSummaryList"]],
}
for k, v in costly.items():
    print(f"COSTO  {k:22s} {v}")
for k, v in idle.items():
    print(f"SIN    {k:22s} {v}")
print("nada que apagar:", not any(costly.values()))
