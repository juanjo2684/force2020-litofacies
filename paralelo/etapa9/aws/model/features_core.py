import numpy as np
import pandas as pd


def interpolate_gaps(df, cols, g_max):
    out = df[cols].copy()
    seg = df["seg"].to_numpy()
    masks = {}
    for c in cols:
        x = out[c].to_numpy(dtype=float).copy()
        na = np.isnan(x)
        start = na & (np.r_[True, ~na[:-1]] | np.r_[True, seg[1:] != seg[:-1]])
        run_id = np.cumsum(start)[na]
        _, first, length = np.unique(run_id, return_index=True, return_counts=True)
        filled = np.zeros(len(x), dtype=bool)
        for a0, n in zip(np.flatnonzero(na)[first], length):
            a, b = a0 - 1, a0 + n
            if n <= g_max and a >= 0 and b < len(x) and seg[a] == seg[a0] == seg[b]:
                x[a0:b] = x[a] + np.arange(1, n + 1) / (n + 1) * (x[b] - x[a])
                filled[a0:b] = True
        out[c] = x
        masks[c] = filled
    return out, pd.DataFrame(masks, index=df.index)


def transform(df, rep):
    """Etapa 6: curvas curadas -> 42 canales (escala de los pliegues 1-4, recorte, faltantes, interpolados)."""
    n_glob = len(rep["globales"])
    med = np.array([rep["mediana"][c] for c in rep["globales"]])
    scale = np.array([rep["escala"][c] for c in rep["globales"]])
    d = df.sort_values(rep["orden_filas"], ignore_index=True)
    d["seg"] = pd.factorize(d["WELL"].astype(str) + "|" + d["depth_segment"].astype(str))[0]
    Xd, it = interpolate_gaps(d, rep["curvas"], rep["g_max"])
    Z = Xd.to_numpy(dtype=float)
    Z[:, :n_glob] = (Z[:, :n_glob] - med) / scale
    Z = np.clip(Z, -rep["clip"], rep["clip"])
    missing = np.isnan(Z)
    Z[missing] = 0.0
    seg = d["seg"].to_numpy()
    starts = np.flatnonzero(np.r_[True, seg[1:] != seg[:-1]])
    spans = list(zip(starts, np.diff(np.r_[starts, len(seg)])))
    keys = d[["WELL", "DEPTH_MD"]].assign(seg=seg)
    return keys, np.hstack([Z, missing, it.to_numpy()]).astype(np.float32), spans
