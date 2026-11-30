import argparse, io, json
import numpy as np
import pandas as pd
from common import IN, OUT, compare, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--min-concordance", type=float, default=0.999)
parser.add_argument("--max-prob-diff", type=float, default=1e-4)
args = parser.parse_args()

CODES = [30000, 65030, 65000, 80000, 74000, 70000, 70032, 88000, 86000, 99000, 90000, 93000]
PCOLS = [f"p_{c}" for c in CODES]
manifest = json.loads(next((IN / "manifest").rglob("manifest.json")).read_text())
pred = pd.concat([pd.read_parquet(p) for p in sorted((IN / "predictions").rglob("*.out"))], ignore_index=True)
P = pred[PCOLS].to_numpy(float)
repro = compare(pred, pd.read_parquet(IN / "custodio" / "pred_prueba_cnn_s0.parquet"), PCOLS)
checks = {
    "archivos": pred["WELL"].nunique() == manifest["pozos"],
    "filas": len(pred) == manifest["filas"],
    "pozos": set(pred["WELL"]) == set(manifest["archivos"].values()),
    "claves_unicas": not pred.duplicated(["WELL", "DEPTH_MD"]).any(),
    "suma_1": float(np.abs(P.sum(1) - 1).max()) < 1e-5,
    "argmax_igual": bool((np.asarray(CODES)[P.argmax(1)] == pred["y_pred"].to_numpy()).all()),
    "sin_etiqueta": "FORCE_2020_LITHOFACIES_LITHOLOGY" not in pred.columns,
    "reproduccion": repro["concordancia_y_pred"] >= args.min_concordance and repro["max_dif_prob"] <= args.max_prob_diff
                    and repro["filas_comparadas"] == repro["filas_referencia"],
}
report = {"status": "passed" if all(checks.values()) else "failed", "controles": checks, "reproduccion_prueba": repro,
          "filas": len(pred), "pozos": int(pred["WELL"].nunique()), "niveles_capa": pred["nivel_capa"].value_counts(normalize=True).to_dict()}
write_json(OUT / "prediction_validation.json", report)
print(report)
if report["status"] != "passed":
    raise SystemExit(f"validacion de predicciones fallida: {checks}")
(OUT).mkdir(parents=True, exist_ok=True)
pred.to_parquet(OUT / "predictions.parquet", index=False)
