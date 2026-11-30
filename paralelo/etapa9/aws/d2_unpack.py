import datetime, hashlib, io, json, sys, zipfile
import boto3
import pandas as pd
import pyarrow.parquet as pq

BUCKET = "force2020-litofacies-637423617828"
ZIP_KEY = "raw/custodio/aws_paquete_c9.zip"
ZIP_SHA = sys.argv[1]
LABELS = ("FORCE_2020_LITHOFACIES_LITHOLOGY", "FORCE_2020_LITHOFACIES_CONFIDENCE")

s3 = boto3.client("s3", region_name="us-east-1")
run_id = datetime.datetime.now(datetime.timezone.utc).strftime("custodio-%Y%m%dT%H%M%SZ")
data = s3.get_object(Bucket=BUCKET, Key=ZIP_KEY)["Body"].read()
assert hashlib.sha256(data).hexdigest() == ZIP_SHA, "el zip no coincide con el de Colab"

files = {}
with zipfile.ZipFile(io.BytesIO(data)) as z:
    for name in z.namelist():
        files[name] = z.read(name)
expected = json.loads(files.pop("huellas.json"))
hashes_ok = {n: hashlib.sha256(b).hexdigest() == expected[n] for n, b in files.items()} | {"lista_completa": set(files) == set(expected) - {"huellas.json"}}

part = pd.read_csv(io.BytesIO(files["etapa4_particion.csv"]))
test_wells = set(part.loc[part["split"] == "test", "WELL"])
curves = pd.read_parquet(io.BytesIO(files["curado_curvas.parquet"]))
labels = pd.read_parquet(io.BytesIO(files["etiquetas_pool.parquet"]))
checks = {
    "huellas": all(hashes_ok.values()),
    "curvas_sin_etiqueta": not set(LABELS) & set(curves.columns),
    "curvas_118_pozos": curves["WELL"].nunique() == 118,
    "etiquetas_sin_pozos_de_prueba": not set(labels["WELL"]) & test_wells and len(test_wells) == 22,
    "etiquetas_96_pozos": labels["WELL"].nunique() == 96,
}
for name, body in files.items():
    s3.put_object(Bucket=BUCKET, Key=f"raw/custodio/run_id={run_id}/{name}", Body=body)
status = "succeeded" if all(checks.values()) else "failed"
s3.put_object(Bucket=BUCKET, Key=f"manifests/custodio/run_id={run_id}/manifest.json", Body=json.dumps(
    {"run_id": run_id, "zip_sha256": ZIP_SHA, "archivos": expected, "estado": status}, indent=2).encode())
s3.put_object(Bucket=BUCKET, Key=f"_quality/custodio/run_id={run_id}/quality.json", Body=json.dumps(
    {"run_id": run_id, "controles": checks, "huellas": hashes_ok, "estado": status}, indent=2, default=bool).encode())

# K-raw sobre todo el bucket: ningun parquet trae columnas de litofacies o confianza de pozos de prueba
leaks = []
for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET):
    for o in page.get("Contents", []):
        if o["Key"].endswith(".parquet"):
            body = s3.get_object(Bucket=BUCKET, Key=o["Key"])["Body"].read()
            if set(LABELS) & set(pq.read_schema(io.BytesIO(body)).names):
                wells = set(pd.read_parquet(io.BytesIO(body), columns=["WELL"])["WELL"])
                if wells & test_wells:
                    leaks.append(o["Key"])
print(checks)
print("run_id:", run_id, "| estado:", status, "| K-raw (etiqueta de prueba en S3):", leaks or "ninguna")
print("curvas:", curves.shape, "| etiquetas:", labels.shape)
