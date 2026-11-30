import hashlib, io, json, sys, tarfile
from pathlib import Path
import pandas as pd

IN = Path("/opt/ml/processing/input")
OUT = Path("/opt/ml/processing/output")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model_package(tar_dir, work="/tmp/model"):
    tar_path = next(Path(tar_dir).rglob("model.tar.gz"))
    with tarfile.open(tar_path) as t:
        t.extractall(work)
    sys.path.insert(0, f"{work}/code")
    import litho_core
    with open(f"{work}/representacion.json") as fh:
        rep = json.load(fh)
    return litho_core, litho_core.load_model(f"{work}/cnn_s0.pt"), rep, sha256(tar_path)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")


def compare(pred, ref, pcols):
    m = pred.merge(ref, on=["WELL", "DEPTH_MD"], suffixes=("", "_ref"), validate="one_to_one")
    dp = (m[pcols].to_numpy(float) - m[[f"{c}_ref" for c in pcols]].to_numpy(float))
    return {"filas_comparadas": len(m), "filas_referencia": len(ref), "concordancia_y_pred": float((m["y_pred"] == m["y_pred_ref"]).mean()),
            "max_dif_prob": float(abs(dp).max())}
