import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from features_core import transform

CODES = [30000, 65030, 65000, 80000, 74000, 70000, 70032, 88000, 86000, 99000, 90000, 93000]
PCOLS = [f"p_{c}" for c in CODES]


class DilatedCNN(nn.Module):
    # mismos modulos que DilatedCNN de la Etapa 7: la carga del state_dict es estricta
    def __init__(self, n_in, n_out, width, dilations, dropout, kernel=3):
        super().__init__()
        self.proj = nn.Conv1d(n_in, width, 1)
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in dilations])
        if kernel == 1:
            self.convs = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in dilations])
        else:
            self.convs = nn.ModuleList([nn.Conv1d(width, width, 3, dilation=d, padding=d) for d in dilations])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Conv1d(width, n_out, 1)

    def forward(self, x, lengths=None):
        m = x[..., -1].unsqueeze(1)
        h = self.proj(x.transpose(1, 2)) * m
        for norm, conv in zip(self.norms, self.convs):
            z = norm(h.transpose(1, 2)).transpose(1, 2) * m
            h = (h + self.drop(torch.relu(conv(z)))) * m
        return self.head(h).transpose(1, 2)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    cfg = ck["cfg"]
    net = DilatedCNN(ck["n_in"], len(ck["classes"]), cfg["width"], cfg["dilations"], cfg["dropout"], cfg.get("kernel", 3))
    net.load_state_dict(ck["state_dict"])
    assert list(ck["classes"]) == CODES
    return net.to(device).eval()


@torch.no_grad()
def predict(net, F, spans, device="cpu"):
    # cada sub-tramo completo como un lote de 1, con el canal de fila real (Etapa 7)
    out = np.zeros((len(F), len(CODES)), dtype=np.float32)
    for a, n in spans:
        x = torch.from_numpy(np.hstack([F[a:a + n], np.ones((n, 1), dtype=np.float32)]))[None].to(device)
        out[a:a + n] = net(x, torch.tensor([n]))[0].cpu().numpy()
    return torch.softmax(torch.from_numpy(out), 1).numpy()


def layer_confidence(keys, prob, high=0.80, mid=0.60):
    """Etapa 8: capa = filas seguidas con la misma clase en el mismo sub-tramo; confianza = media de p de su clase."""
    yp = prob.argmax(1)
    seg = keys["seg"].to_numpy()
    layer = np.cumsum(np.r_[True, (yp[1:] != yp[:-1]) | (seg[1:] != seg[:-1])]) - 1
    rows = np.bincount(layer)
    conf = np.bincount(layer, weights=prob[np.arange(len(prob)), yp].astype(np.float64)) / rows
    level = np.where(conf >= high, "alta", np.where(conf >= mid, "media", "baja"))
    return layer, conf[layer], level[layer]


def predict_wells(df, rep, net, device="cpu"):
    keys, F, spans = transform(df, rep)
    prob = predict(net, F, spans, device)
    layer, conf, level = layer_confidence(keys, prob)
    out = pd.DataFrame(prob, columns=PCOLS)
    out.insert(0, "y_pred", np.asarray(CODES)[prob.argmax(1)])
    out.insert(0, "DEPTH_MD", keys["DEPTH_MD"].to_numpy())
    out.insert(0, "WELL", keys["WELL"].to_numpy())
    return out.assign(capa=layer, confianza_capa=conf, nivel_capa=level)
