import io, json, sys
import boto3
import pandas as pd
from awsglue.utils import getResolvedOptions

args = getResolvedOptions(sys.argv, ["bucket", "raw_run_id", "custodio_run_id", "run_id"])
BUCKET, RUN_ID = args["bucket"], args["run_id"]
LABELS = ("FORCE_2020_LITHOFACIES_LITHOLOGY", "FORCE_2020_LITHOFACIES_CONFIDENCE")
s3 = boto3.client("s3")


def read_parquet(key, columns=None):
    return pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()), columns=columns)


raw = pd.concat([read_parquet(f"raw/force2020/source={s}/run_id={args['raw_run_id']}/part-0.parquet")
                 for s in ("train", "hidden_test", "leaderboard_test")], ignore_index=True)
cur = read_parquet(f"raw/custodio/run_id={args['custodio_run_id']}/curado_curvas.parquet")

keys = raw[["WELL", "DEPTH_MD"]].merge(cur[["WELL", "DEPTH_MD"]], how="outer", indicator=True)
blocking = {
    "sin_etiqueta": not set(LABELS) & set(cur.columns),
    "pozos_118": cur["WELL"].nunique() == 118,
    "claves_iguales_a_raw": bool((keys["_merge"] == "both").all()) and len(cur) == len(raw),
    "claves_unicas": not cur.duplicated(["WELL", "DEPTH_MD"]).any(),
}
# observable: que hizo la curacion de la Etapa 2 con cada curva original
both = raw.merge(cur, on=["WELL", "DEPTH_MD"], suffixes=("_raw", ""))
observed = {}
for c in [c for c in raw.columns if c in cur.columns and c not in ("WELL", "DEPTH_MD") and pd.api.types.is_numeric_dtype(raw[c])]:
    r, k = both[f"{c}_raw"], both[c]
    observed[c] = {"igual": float(((r == k) | (r.isna() & k.isna())).mean()), "enmascarado": float((r.notna() & k.isna()).mean()),
                   "cambiado": float((r.notna() & k.notna() & (r != k)).mean())}
status = "succeeded" if all(blocking.values()) else "failed"
quality = {"run_id": RUN_ID, "bloqueantes": blocking, "observables": observed, "filas": len(cur), "estado": status}
s3.put_object(Bucket=BUCKET, Key=f"_quality/curated/run_id={RUN_ID}/quality.json", Body=json.dumps(quality, indent=2, default=bool).encode())
if status != "succeeded":
    raise RuntimeError(f"curated bloqueado: {blocking}")
buf = io.BytesIO()
cur.to_parquet(buf, index=False)
s3.put_object(Bucket=BUCKET, Key=f"curated/force2020/run_id={RUN_ID}/part-0.parquet", Body=buf.getvalue())
s3.put_object(Bucket=BUCKET, Key=f"manifests/curated/run_id={RUN_ID}/manifest.json", Body=json.dumps(
    {"run_id": RUN_ID, "raw_run_id": args["raw_run_id"], "custodio_run_id": args["custodio_run_id"], "filas": len(cur),
     "pozos": int(cur["WELL"].nunique()), "columnas": list(cur.columns), "estado": status}, indent=2).encode())
print(json.dumps(blocking, default=bool))
