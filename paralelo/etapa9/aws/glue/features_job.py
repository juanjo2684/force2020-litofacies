import io, json, sys
import boto3
import numpy as np
import pandas as pd
from awsglue.utils import getResolvedOptions
from features_core import transform

args = getResolvedOptions(sys.argv, ["bucket", "curated_run_id", "custodio_run_id", "run_id"])
BUCKET, RUN_ID = args["bucket"], args["run_id"]
s3 = boto3.client("s3")
cur = pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=f"curated/force2020/run_id={args['curated_run_id']}/part-0.parquet")["Body"].read()))
rep = json.loads(s3.get_object(Bucket=BUCKET, Key=f"raw/custodio/run_id={args['custodio_run_id']}/representacion.json")["Body"].read())

# Etapa 6 con los estadisticos de los pliegues 1-4 guardados: no se reajusta nada
keys, F, spans = transform(cur, rep)
feat = pd.concat([keys.reset_index(drop=True), pd.DataFrame(F, columns=rep["canales"])], axis=1)
blocking = {
    "filas": len(feat) == len(cur),
    "canales_42": F.shape[1] == len(rep["canales"]) == 42,
    "finitos": bool(np.isfinite(F).all()),
    "recorte": float(np.abs(F[:, :len(rep["curvas"])]).max()) <= rep["clip"],
}
status = "succeeded" if all(blocking.values()) else "failed"
s3.put_object(Bucket=BUCKET, Key=f"_quality/features/run_id={RUN_ID}/quality.json", Body=json.dumps(
    {"run_id": RUN_ID, "bloqueantes": blocking, "subtramos": len(spans), "estado": status}, indent=2, default=bool).encode())
if status != "succeeded":
    raise RuntimeError(f"features bloqueado: {blocking}")
buf = io.BytesIO()
feat.to_parquet(buf, index=False)
s3.put_object(Bucket=BUCKET, Key=f"features/force2020/run_id={RUN_ID}/part-0.parquet", Body=buf.getvalue())
s3.put_object(Bucket=BUCKET, Key=f"manifests/features/run_id={RUN_ID}/manifest.json", Body=json.dumps(
    {"run_id": RUN_ID, "curated_run_id": args["curated_run_id"], "representacion": "raw/custodio/run_id=" + args["custodio_run_id"] + "/representacion.json",
     "filas": len(feat), "subtramos": len(spans), "estado": status}, indent=2).encode())
print(json.dumps(blocking, default=bool))
