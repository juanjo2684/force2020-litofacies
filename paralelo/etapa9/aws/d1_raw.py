import datetime, hashlib, io, json, urllib.request, zipfile
import boto3
import pandas as pd
import pyarrow.parquet as pq

BUCKET = "force2020-litofacies-637423617828"
BASE = "https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/master/lithology_competition/data"
LABELS = ("FORCE_2020_LITHOFACIES_LITHOLOGY", "FORCE_2020_LITHOFACIES_CONFIDENCE")
# tamano, git blob sha1 y conteos verificados en la Etapa 1 (sesion 1); leaderboard_test_target.csv no se descarga
SOURCES = {
    "train": ("train.zip", 91653972, "e1c846321d64388af6d971e8626cabd2e8b22f36", 1170511, 98),
    "hidden_test": ("hidden_test.csv", 30292497, "2c6adce79789ee9a0f09a1b3f664be0422023a4f", 122397, 10),
    "leaderboard_test": ("leaderboard_test_features.csv", 31688732, "7153017194f89b36ab17b37ff2079adbdc18cee5", 136786, 10),
}

s3 = boto3.client("s3", region_name="us-east-1")
run_id = datetime.datetime.now(datetime.timezone.utc).strftime("raw-%Y%m%dT%H%M%SZ")


def git_blob_sha1(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def read_without_labels(name, data):
    # las columnas de litofacies y confianza se excluyen al leer: nunca se cargan
    keep = lambda c: c not in LABELS
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as z, z.open("train.csv") as fh:
            return pd.read_csv(fh, sep=";", usecols=keep, low_memory=False)
    return pd.read_csv(io.BytesIO(data), sep=";", usecols=keep, low_memory=False)


manifest = {"run_id": run_id, "bucket": BUCKET, "origen": BASE, "columnas_excluidas": list(LABELS), "fuentes": {}}
quality = {"run_id": run_id, "controles": {}}
all_wells = set()
for source, (name, size, blob, rows, wells) in SOURCES.items():
    data = urllib.request.urlopen(f"{BASE}/{name}").read()
    df = read_without_labels(name, data)
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    body = buf.getvalue()
    key = f"raw/force2020/source={source}/run_id={run_id}/part-0.parquet"
    s3.put_object(Bucket=BUCKET, Key=key, Body=body)
    all_wells |= set(df["WELL"])
    manifest["fuentes"][source] = {
        "archivo": name, "bytes": len(data), "git_blob_sha1": git_blob_sha1(data), "sha256_original": hashlib.sha256(data).hexdigest(),
        "filas": len(df), "pozos": int(df["WELL"].nunique()), "columnas": list(df.columns),
        "s3_key": key, "sha256_parquet": hashlib.sha256(body).hexdigest()}
    quality["controles"][source] = {
        "tamano": len(data) == size, "git_blob": git_blob_sha1(data) == blob,
        "filas": len(df) == rows, "pozos": df["WELL"].nunique() == wells,
        "sin_etiqueta": not set(LABELS) & set(df.columns)}
quality["controles"]["pozos_totales_118"] = len(all_wells) == 118
quality["estado"] = "succeeded" if all(v if isinstance(v, bool) else all(v.values()) for v in quality["controles"].values()) else "failed"
manifest["estado"] = quality["estado"]

for key, obj in ((f"manifests/raw/run_id={run_id}/manifest.json", manifest), (f"_quality/raw/run_id={run_id}/quality.json", quality)):
    s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(obj, indent=2, default=bool).encode())

# K-raw: ningun objeto parquet del bucket trae columnas de litofacies o confianza
schemas = {}
for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET):
    for o in page.get("Contents", []):
        if o["Key"].endswith(".parquet"):
            body = s3.get_object(Bucket=BUCKET, Key=o["Key"])["Body"].read()
            schemas[o["Key"]] = pq.read_schema(io.BytesIO(body)).names
k_raw = all(not set(LABELS) & set(cols) for cols in schemas.values())

for source, c in quality["controles"].items():
    print(source, c)
print("run_id:", run_id, "| estado:", quality["estado"], "| K-raw (sin etiqueta en ningun parquet):", k_raw, "| parquet revisados:", len(schemas))
for source, m in manifest["fuentes"].items():
    print(source, m["filas"], "filas,", m["pozos"], "pozos | parquet", m["sha256_parquet"][:8])
