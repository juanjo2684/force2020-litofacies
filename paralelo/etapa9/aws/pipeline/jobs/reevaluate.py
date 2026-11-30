import argparse, sys
import pandas as pd
from common import IN, OUT, compare, load_model_package, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--gate-logistic", type=float, required=True)
parser.add_argument("--gate-constant", type=float, required=True)
parser.add_argument("--min-concordance", type=float, default=0.999)
parser.add_argument("--max-prob-diff", type=float, default=1e-4)
args = parser.parse_args()

lc, net, rep, artifact_sha = load_model_package(IN / "model")
cust = IN / "custodio"
sys.path.insert(0, str(cust))
from metricas import evaluate, strata

part = pd.read_csv(cust / "etapa4_particion.csv", dtype={"fold": "Int64"})
fold0 = set(part.loc[(part["split"] != "test") & (part["fold"] == 0), "WELL"])
cur = pd.read_parquet(next((IN / "curated").rglob("*.parquet")))
cur = cur[cur["WELL"].isin(fold0)]
pred = lc.predict_wells(cur, rep, net)

labels = pd.read_parquet(cust / "etiquetas_pool.parquet")
table = pred.merge(labels, on=["WELL", "DEPTH_MD"], validate="one_to_one").merge(
    cur[["WELL", "DEPTH_MD", "depth_segment"]], on=["WELL", "DEPTH_MD"], validate="one_to_one")
table["stratum"] = strata(table["WELL"], table["DEPTH_MD"], table["depth_segment"])
result = evaluate(table[["WELL", "stratum"]].assign(y_true=table["FORCE_2020_LITHOFACIES_LITHOLOGY"], y_pred=table["y_pred"]))
score = result["principal"]["score_pozo"]
repro = compare(pred, pd.read_parquet(cust / "pred_pliegue0_cnn_s0.parquet"), lc.PCOLS)

report = {
    "artifact_sha256": artifact_sha, "model_version": "cnn_s0", "representacion": "Etapa 6, pliegues 1-4",
    "pozos_pliegue0": len(fold0), "filas": len(pred), "score_pozo_pliegue0": score,
    "compuerta": {"logistica": args.gate_logistic, "constante": args.gate_constant},
    "lift_vs_logistica": score - args.gate_logistic, "lift_vs_constante": score - args.gate_constant,
    "reproduccion_pliegue0": repro,
    "reproduccion_ok": repro["concordancia_y_pred"] >= args.min_concordance and repro["max_dif_prob"] <= args.max_prob_diff
                       and repro["filas_comparadas"] == repro["filas_referencia"],
}
write_json(OUT / "artifact_validation.json", report)
write_json(OUT / "evaluation.json", {"pliegue0": result})
print(report)
