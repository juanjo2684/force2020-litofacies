import argparse, re
import pandas as pd
from common import IN, OUT, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--set", default="test")
args = parser.parse_args()

part = pd.read_csv(IN / "custodio" / "etapa4_particion.csv", dtype={"fold": "Int64"})
part["set"] = part["split"].where(part["split"] == "test", "fold" + part["fold"].astype(str))
wells = sorted(part.loc[part["set"] == args.set, "WELL"])
cur = pd.read_parquet(next((IN / "curated").rglob("*.parquet")))
assert "FORCE_2020_LITHOFACIES_LITHOLOGY" not in cur.columns

files = {}
(OUT / "data").mkdir(parents=True, exist_ok=True)
for w in wells:
    # un objeto por pozo completo: Batch Transform lo envia entero en una sola invocacion
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", w) + ".parquet"
    cur[cur["WELL"] == w].to_parquet(OUT / "data" / name, index=False)
    files[name] = w
write_json(OUT / "manifest" / "manifest.json", {"conjunto": args.set, "pozos": len(wells), "filas": int(cur["WELL"].isin(wells).sum()), "archivos": files})
print(args.set, len(wells), "pozos")
