import io, json, os
import pandas as pd
import torch
from litho_core import load_model, predict_wells

torch.set_num_threads(max(1, os.cpu_count() or 1))


def model_fn(model_dir):
    with open(os.path.join(model_dir, "representacion.json")) as fh:
        rep = json.load(fh)
    return {"net": load_model(os.path.join(model_dir, "cnn_s0.pt")), "rep": rep}


def input_fn(body, content_type):
    # un objeto = las curvas curadas de uno o mas pozos completos (sin etiqueta)
    assert content_type == "application/x-parquet", content_type
    return pd.read_parquet(io.BytesIO(body))


def predict_fn(df, model):
    return predict_wells(df, model["rep"], model["net"])


def output_fn(pred, accept):
    buf = io.BytesIO()
    pred.to_parquet(buf, index=False)
    return buf.getvalue()
