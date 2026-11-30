"""Genera cifras_finales.md y cifras_finales.csv a partir de los archivos registrados.

Uso: python cifras_finales.py <raiz_repo> <carpeta_drive>
<carpeta_drive> contiene las copias de los archivos que solo están en el Drive del custodio:
registro_prueba.json y resultados_prueba.json (paralelo/etapa9/prueba/),
etapa1_inventario_pozos.csv y etapa1_faltantes_pozo_curva.csv (raíz de la carpeta).
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])
DRIVE = Path(sys.argv[2])
DRIVE_PATHS = {
    "registro_prueba.json": "paralelo/etapa9/prueba/registro_prueba.json",
    "resultados_prueba.json": "paralelo/etapa9/prueba/resultados_prueba.json",
    "etapa1_inventario_pozos.csv": "etapa1_inventario_pozos.csv",
    "etapa1_faltantes_pozo_curva.csv": "etapa1_faltantes_pozo_curva.csv",
}
NOTEBOOK = "paralelo/notebook/Proyecto_Integrador_II.ipynb"
OUT = ROOT / "paralelo" / "etapa10"

REGISTRO_SHA = "28a2c732ba82fc84ebafc51f3e5c82556c3bb51cb8f4e2792d300eac5abb3b6d"
RESULTADOS_SHA = "8f23e60485de5cb8804645673cbb308027e9a32797534929e92f5c1b2631de00"

HEADER = """# Cifras finales — fuente única (Etapa 10)

Generado por `cifras_finales.py` a partir de archivos registrados. No se edita a mano. Toda cifra del informe, del README y de las diapositivas cita su `id`; un número que no esté aquí no se usa.

- **Puntaje**: puntaje de penalización de FORCE 2020 promediado por pozo. Cada error cuesta según qué tan distintas son las dos rocas (confundir arena con arena arcillosa cuesta menos que arena con sal). 0 es perfecto; más alto (menos negativo) es mejor.
- **Diferencia**: A − B por pozo, con IC 95% por bootstrap de pozos. *Real* si el IC excluye 0; *robusto* si también lo excluye el IC corregido por comparaciones múltiples (Bonferroni).
- **Conjuntos**: validación cruzada = 96 pozos del pool; pliegue 0 = 20 pozos usados en el diseño; prueba = 22 pozos no vistos, evaluados una sola vez (2026-11-30 09:05).
- **Huella**: primeros 8 caracteres del SHA-256 del archivo. Los archivos marcados "Drive" no están en el repositorio: los de la prueba (`registro_prueba.json` `28a2c732…`, `resultados_prueba.json` `8f23e604…`) y los dos productos de la Etapa 1 (inventario de pozos y matriz de faltantes). Las cifras de las Etapas 1 a 3 que no tienen archivo propio se leen de las salidas del notebook versionado, con el número de celda.
- **Grupo aws**: sus cifras vienen del registro de ejecución versionado (`docs/paralelo/etapa9-aws.md`), no de un archivo de salida; las salidas están en S3.

## Mensaje central, verificado contra los archivos

1. En pozos no vistos, `cnn_s0` supera con claridad al constante (T07).
2. No supera a la regresión logística (T06) ni a la misma CNN sin contexto vertical (T08).
3. La ventaja medida en el pliegue 0 (P07, P10) se redujo en la prueba: `cnn_s0` cayó de −0.637 a −0.807 (T11); la logística apenas cambió (T12).

## Excluidas por no tener archivo de origen

- Número de parámetros de las redes (solo en los documentos de la Etapa 7).
- Demostración de la partición aleatoria por filas, "copia del vecino" −0.083 frente a −1.221 (solo en `docs/protocolo/etapa4-objetivo4-particion-aleatoria.md`).

## Tabla
"""

rows = []
_hashes = {}


def sha(path):
    if path not in _hashes:
        _hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _hashes[path]


def src(rel):
    return DRIVE / rel if rel in DRIVE_PATHS else ROOT / rel


def load(rel):
    p = src(rel)
    return json.loads(p.read_text(encoding="utf-8")) if p.suffix == ".json" else pd.read_csv(p)


def cell_output(i):
    nb = json.loads(src(NOTEBOOK).read_text(encoding="utf-8"))
    text = ""
    for o in nb["cells"][i].get("outputs", []):
        text += "".join(o.get("text", [])) if "text" in o else "".join(o.get("data", {}).get("text/plain", []))
    return text


def cell_table(i):
    rows, header = {}, None
    for line in cell_output(i).splitlines():
        parts = line.split()
        if not parts:
            continue
        if header is None:
            if all(p.isupper() for p in parts):
                header = parts
            continue
        if len(parts) == len(header) + 1:
            try:
                rows[parts[0]] = dict(zip(header, map(float, parts[1:])))
            except ValueError:
                pass
    return rows


def add(cid, grupo, cifra, valor, mide, rel, exacto=""):
    fuente = f"Drive {DRIVE_PATHS[rel]}" if rel in DRIVE_PATHS else rel
    rows.append(dict(id=cid, grupo=grupo, cifra=cifra, valor=valor, mide=mide,
                     fuente=fuente, huella=sha(src(rel))[:8], exacto=str(exacto)))


def f3(x):
    fmt = ".4f" if abs(x) < 0.001 else ".3f"
    return f"{x:+{fmt}}" if x > 0 else f"{x:{fmt}}"


def contrast(c, n):
    ic = c["ic95"]
    veredicto = "real" if c["real"] else "no real"
    if c.get("robusto"):
        veredicto += ", robusto"
    return f"{f3(c['diferencia'])} [{ic[0]:.3f}, {ic[1]:.3f}]; gana en {c['gana_a']} de {n}; {veredicto}"


def score(s, lo, hi):
    return f"{s:.3f} [{lo:.3f}, {hi:.3f}]"


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


assert sha(src("registro_prueba.json")) == REGISTRO_SHA
assert sha(src("resultados_prueba.json")) == RESULTADOS_SHA

PUNTAJE = "puntaje de penalización de FORCE promediado por pozo; 0 es perfecto, más alto es mejor"
DIF = "diferencia pareada por pozo (A − B), IC 95% bootstrap por pozo; real si el IC excluye 0"

# Datos y partición
man = load("manifiesto_datos.json")
cons = man["archivos"]["etapa1_pool_consolidado.parquet"]
add("D01", "datos", "pozos del conjunto FORCE 2020 con etiqueta", f"{cons['pozos']}",
    "pozos del archivo consolidado", "manifiesto_datos.json")
add("D02", "datos", "filas (una por muestra de profundidad)", f"{cons['filas']:,}",
    "filas del archivo consolidado", "manifiesto_datos.json")
add("D03", "datos", "clases de litofacies", f"{len(man['etapa4_particion']['etiquetas'][:12])}",
    "etiquetas de clase de la partición", "manifiesto_datos.json")

part = load("etapa4_particion.csv")
pool = part[part.split == "cv"]
add("D04", "datos", "pozos de prueba (reservados, uso único)", f"{(part.split == 'test').sum()}",
    "pozos con split = test", "etapa4_particion.csv")
add("D05", "datos", "pozos del pool de diseño", f"{len(pool)}", "pozos con split = cv",
    "etapa4_particion.csv")
add("D06", "datos", "pozos del pliegue 0 (validación fija)", f"{(pool.fold == 0).sum()}",
    "pozos con fold = 0", "etapa4_particion.csv")
add("D07", "datos", "pozos de entrenamiento (pliegues 1–4)", f"{(pool.fold != 0).sum()}",
    "pozos con fold 1–4", "etapa4_particion.csv")

step = pd.read_parquet(src("paralelo/etapa7/pred_pliegue0_cnn_s0.parquet")).groupby("WELL").DEPTH_MD.diff().round(4).mode()[0]
add("D09", "datos", "paso de muestreo en profundidad", f"{step:.3f} m",
    "diferencia de profundidad más frecuente entre filas consecutivas (pozos del pliegue 0)",
    "paralelo/etapa7/pred_pliegue0_cnn_s0.parquet", step)
add("D10", "datos", "filas por pozo, promedio", f"{cons['filas'] / cons['pozos']:,.0f}",
    "aritmética de D02 / D01", "manifiesto_datos.json", cons["filas"] / cons["pozos"])

reg = load("registro_prueba.json")[0]
add("D08", "datos", "filas de prueba", f"{reg['filas']:,}", "filas evaluadas en la prueba",
    "registro_prueba.json")

inv = load("etapa1_inventario_pozos.csv")
conf = (inv.archivo_origen != "leaderboard_test").sum()
add("D11", "datos", "pozos con la confianza del intérprete", f"{conf} de {len(inv)}",
    "pozos fuera del grupo leaderboard de la competencia, cuyo archivo no trae esa columna",
    "etapa1_inventario_pozos.csv", conf)
for grp, g in inv.groupby("archivo_origen", sort=False):
    add(f"D{ {'train': 18, 'hidden_test': 19, 'leaderboard_test': 20}[grp] }", "datos", f"grupo {grp} de la competencia",
        f"{len(g)} pozos, {g.n_filas.sum():,} filas", "pozos y filas por grupo de origen", "etapa1_inventario_pozos.csv")
add("D21", "datos", "filas por pozo, mínimo y máximo", f"{inv.n_filas.min():,} y {inv.n_filas.max():,}",
    "extremos de filas por pozo", "etapa1_inventario_pozos.csv")
test_wells = set(part[part.split == "test"].WELL)
in_train = inv[inv.pozo.isin(test_wells) & (inv.archivo_origen == "train")].shape[0]
add("D22", "datos", "pozos de prueba que estaban en el entrenamiento de la competencia", f"{in_train} de {len(test_wells)}",
    "cruce de la partición con el grupo de origen", "etapa1_inventario_pozos.csv", in_train)
miss = load("etapa1_faltantes_pozo_curva.csv").set_index("WELL").drop(columns=["X_LOC", "Y_LOC", "Z_LOC"])
never = miss == 100
add("D12", "datos", "curvas de registro en el conjunto", f"{miss.shape[1]}", "columnas de curvas de la matriz de faltantes",
    "etapa1_faltantes_pozo_curva.csv")
add("D13", "datos", "curvas medidas en los 118 pozos", f"{(never.sum() == 0).sum()}",
    "curvas sin ningún pozo con 100% de faltante", "etapa1_faltantes_pozo_curva.csv")
add("D14", "datos", "máximo de curvas medidas en un pozo", f"{(~never).sum(axis=1).max()}",
    "curvas con menos de 100% de faltante, por pozo", "etapa1_faltantes_pozo_curva.csv")
add("D15", "datos", "curvas nunca medidas por pozo, promedio", f"{never.sum(axis=1).mean():.1f}",
    "curvas con 100% de faltante, promedio sobre 118 pozos", "etapa1_faltantes_pozo_curva.csv",
    never.sum(axis=1).mean())

add("D23", "datos", "columnas de la tabla curada", f"{man['archivos']['etapa2_pool_curado.parquet']['columnas']}",
    "manifiesto de la Etapa 2", "manifiesto_datos.json")
full, absent, partial = cell_output(26).split()[:3]
add("D24", "datos", "pares pozo–curva completos, nunca medidos y parciales",
    f"{full}, {absent} y {partial} de {miss.size}",
    "0%, 100% y faltante intermedio, con el filtro de centinelas corregido (Etapa 1, celda 26)", NOTEBOOK)
add("D25", "datos", "pozos con etiqueta en todas sus filas", f"{(inv.pct_cobertura == 100).sum()} de {len(inv)}",
    "cobertura de la litofacies por pozo", "etapa1_inventario_pozos.csv")

classes = {}
for line in cell_output(24).splitlines():
    parts = line.split()
    if len(parts) >= 3 and parts[-2].isdigit():
        classes[" ".join(parts[:-2])] = float(parts[-1])
class_wells = {}
for line in cell_output(24).split("clase")[1].splitlines():
    parts = line.split()
    if len(parts) == 2 and parts[1].isdigit():
        class_wells[parts[0]] = int(parts[1])
for k, (name, pct_) in enumerate(classes.items(), start=1):
    add(f"C{k:02d}", "clases", f"{name}: filas y pozos", f"{pct_:.2f}% en {class_wells[name]} pozos",
        "porcentaje de filas etiquetadas y pozos donde aparece (Etapa 1, celda 24 del notebook)", NOTEBOOK, pct_)
top3 = classes["Shale"] + classes["Sandstone"] + classes["Sandstone/Shale"]
add("D16", "datos", "filas etiquetadas como lutita", f"{classes['Shale']:.1f}%",
    "proporción de filas de los 118 pozos (Etapa 1, celda 24 del notebook)", NOTEBOOK, classes["Shale"])
add("D17", "datos", "filas de lutita, arenisca y arenisca arcillosa", f"{top3:.1f}%",
    "suma de las tres clases mayoritarias (Etapa 1, celda 24 del notebook)", NOTEBOOK, top3)

rho = {}
for line in cell_output(117).splitlines():
    parts = line.split()
    if parts and parts[0].startswith("rho_"):
        rho[parts[0]] = float(parts[1])
add("E01", "eda", "autocorrelación de GR entre lecturas consecutivas", f"{rho['rho_1']:.3f}",
    "ACF agregada a 0.152 m (Etapa 3, celda 117 del notebook)", NOTEBOOK, rho["rho_1"])

# Ventana W (Etapa 3) y su verificación con la etiqueta
rep = load("paralelo/etapa6/representacion.json")
add("W01", "ventana", "ventana W_ref", f"{rep['L']} filas ({(rep['L'] - 1) * 0.1524:.1f} m)",
    "largo del recorte de entrenamiento, fijado en la Etapa 3 antes de modelar; paso de 0.1524 m de FORCE 2020",
    "paralelo/etapa6/representacion.json")
vw = load("paralelo/etapa5/matriz_transicion/verificacion_W.json")["poblaciones"]["todas las filas"]
add("W02", "ventana", "W con los contactos de la etiqueta (pliegues 1–4)",
    f"{vw['W_hi']:.0f} filas [{vw['W_ic_lo']:.0f}, {vw['W_ic_hi']:.0f}]",
    "mismo criterio de la Etapa 3 aplicado a la etiqueta; IC por pozos",
    "paralelo/etapa5/matriz_transicion/verificacion_W.json")

summary = {}
for i in (117, 118, 119):
    for k, v in cell_table(i).items():
        summary.setdefault(k, {}).update(v)
for cid, key, dist in [("E02", "rho_25", "3.8 m"), ("E03", "rho_125", "19 m"), ("E04", "rho_500", "76 m")]:
    add(cid, "eda", f"autocorrelación de GR a {dist}", f"{summary[key]['GR']:.3f}",
        "ACF agregada (Etapa 3, celda 117 del notebook)", NOTEBOOK, summary[key]["GR"])
ar1 = summary["rho_1"]["GR"] ** 500
add("E05", "eda", "autocorrelación a 76 m de un autorregresivo de orden 1 con la misma ρ(1)", f"{ar1:.3f}",
    "aritmética: E01 elevado a 500", NOTEBOOK, ar1)
rock = ["GR", "RDEP", "NPHI", "RHOB", "DTC", "RMED", "PEF", "RSHA", "DTS", "RXO", "RMIC", "SGR"]
direct = [summary["direct_m"][c] for c in rock]
add("E06", "eda", "escala directa de las 12 curvas de roca", f"{min(direct):.1f} a {max(direct):.1f} m",
    "último rezago con autocorrelación parcial apreciable (Etapa 3, celdas 117 a 119)", NOTEBOOK)
add("E07", "eda", "ADF en GR: tramos que rechazan la caminata aleatoria",
    f"{100 * summary['adf_reject']['GR']:.0f}%; {100 * summary['adf_reject_long']['GR']:.0f}% en tramos largos",
    "rechazo al 5%, regla de rezagos del curso; largos = 10 000 filas o más (celda 117)", NOTEBOOK)
add("E08", "eda", "mediana del coeficiente γ̂ de la ADF en GR", f"{summary['gamma_median']['GR']:.3f}",
    "velocidad de regreso al nivel (celda 117)", NOTEBOOK, summary["gamma_median"]["GR"])
add("E09", "eda", "varianza de GR por debajo de 4.6 m y por encima de 76 m",
    f"{100 * summary['share_lt_4.6']['GR']:.1f}% y {100 * summary['share_gt_76']['GR']:.0f}%",
    "fracción del espectro (segmentos de 8 000 filas, celda 117)", NOTEBOOK)

ccf = {}
for line in cell_output(127).splitlines():
    parts = line.split()
    if len(parts) == 15 and "-" in parts[0]:
        ccf[parts[0]] = (float(parts[4]), float(parts[5]))
core_pairs = [k for k in ccf if k not in ("RDEP-RMED", "PEF-RHOB")]
add("E10", "eda", "correlación cruda RHOB–DTC", f"{ccf['RHOB-DTC'][0]:.3f}",
    "correlación en la misma profundidad antes de preblanquear (celda 127)", NOTEBOOK, ccf["RHOB-DTC"][0])
pw_max = max(abs(ccf[k][1]) for k in core_pairs)
add("E11", "eda", "máxima correlación preblanqueada entre curvas núcleo", f"{pw_max:.3f}",
    "valor absoluto, 10 pares de las 5 curvas núcleo (celda 127)", NOTEBOOK, pw_max)

first = cell_output(131).splitlines()[0].split()
add("E12", "eda", "tramos y pozos del análisis de puntos de cambio", f"{first[0]} tramos de {first[1]} pozos",
    "tramos de al menos 2 000 filas con las 5 curvas núcleo (celda 131)", NOTEBOOK)
pelt = {}
for line in cell_output(132).splitlines():
    parts = line.split()
    if len(parts) == 9 and parts[0].replace(".", "").isdigit():
        pelt[parts[0]] = parts
add("E13", "eda", "espesor mediano y contactos por km, β = 31.6 y β = 562",
    f"{float(pelt['31.62'][4]):.1f} → {float(pelt['562.34'][4]):.0f} m; {float(pelt['31.62'][2]):.0f} → {float(pelt['562.34'][2]):.0f} por km",
    f"rango confiable de β; {len(pelt)} valores en la grilla (celda 132)", NOTEBOOK)
tops = [l.split() for l in cell_output(133).split("\nGROUP\n")[0].splitlines() if l.strip().startswith("31.623")][0]
add("E14", "eda", "topes de formación con un contacto a 2 m o menos, β = 31.6",
    f"{100 * float(tops[2]):.0f}% (azar {100 * float(tops[3]):.0f}%)", "sensibilidad frente a cortes al azar (celda 133)", NOTEBOOK)
dist = [l.split() for l in cell_output(136).splitlines() if l.strip().startswith("31.62")][0]
add("E15", "eda", "distancia de una fila al contacto más cercano, β = 31.6",
    f"mediana {float(dist[5]):.1f} a {float(dist[8]):.1f} m; percentil 90 {float(dist[7]):.1f} a {float(dist[10]):.1f} m",
    "cota baja y alta según el tratamiento de los bordes (celda 136)", NOTEBOOK)
wt = {}
for line in cell_output(137).splitlines():
    parts = line.split()
    if len(parts) == 9 and parts[0] in ("17.8", "31.6", "56.2"):
        wt[parts[0]] = parts
add("W04", "ventana", "medio ancho h y sensibilidad de W",
    f"h = {float(wt['31.6'][1]):.0f}; W = {float(wt['17.8'][2]):.0f} y {float(wt['56.2'][2]):.0f} con β = 17.8 y 56.2",
    "percentil 90 de la distancia al contacto, ponderado por pozo (celda 137)", NOTEBOOK)
add("W05", "ventana", "hueco máximo que se interpola (G_max)", f"{rep['g_max']} filas", "representación de la Etapa 6",
    "paralelo/etapa6/representacion.json")
cfg7 = load("paralelo/etapa7/config.json")
add("W03", "ventana", "campo receptivo de la CNN", f"{cfg7['campo_receptivo_cnn']} filas",
    "filas de contexto vertical que ve cada predicción", "paralelo/etapa7/config.json")

perm = load("paralelo/etapa5/matriz_transicion/permanencias.csv").set_index(pd.Index(load("paralelo/etapa5/matriz_transicion/permanencias.csv").iloc[:, 0]))
main3 = ["Sh", "Ss", "SsSh"]
add("H01", "markov", "permanencia media en lutita, arenisca y arenisca arcillosa",
    " / ".join(f"{perm.loc[c, 'perm_m']:.1f}" for c in main3) + " m",
    "espesor medio implícito en la diagonal de la matriz de transición (pliegues 1–4)",
    "paralelo/etapa5/matriz_transicion/permanencias.csv")
ratio = [perm.loc[c, "pozo_p90"] / perm.loc[c, "pozo_p10"] for c in main3]
add("H02", "markov", "variación de la permanencia entre pozos (P90/P10) en las tres clases mayoritarias",
    f"{min(ratio):.0f} a {max(ratio):.0f} veces", "una cadena homogénea supone el mismo valor en todos los pozos",
    "paralelo/etapa5/matriz_transicion/permanencias.csv")
esp = load("paralelo/etapa5/matriz_transicion/espesores_por_clase.csv")
cv = esp[esp.capas >= 1000].cv
add("H03", "markov", "coeficiente de variación del espesor de capa", f"{cv.min():.1f} a {cv.max():.1f}",
    "las 5 clases con 1 000 capas o más; una distribución geométrica da cerca de 1",
    "paralelo/etapa5/matriz_transicion/espesores_por_clase.csv")
pers = load("paralelo/etapa5/matriz_transicion/persistencia.csv").set_index("m")
add("H04", "markov", "persistencia de la etiqueta a 25.7 m: observada y según la cadena",
    f"{pers.loc[25.7, 'obs']:.2f} y {pers.loc[25.7, 'cadena']:.2f} (+{pers.loc[25.7, 'obs_menos_cadena']:.2f})",
    "probabilidad de seguir en la misma clase; la cadena de orden 1 olvida antes",
    "paralelo/etapa5/matriz_transicion/persistencia.csv")

add("M01", "redes", "canales de entrada", f"{len(rep['canales'])} + 1",
    f"{len(rep['curvas'])} curvas escaladas, {len(rep['curvas'])} marcas de faltante y {len(rep['curvas'])} de interpolado, más la marca de fila real",
    "paralelo/etapa6/representacion.json")
bor = load("paralelo/etapa6/bordes.json")
add("M02", "redes", "recortes de entrenamiento", f"{bor['entradas']:,} de {bor['nucleo']} filas, paso {bor['paso']}",
    f"con {bor['margen']} filas de contexto a cada lado ({bor['largo_entrada']} filas de entrada)", "paralelo/etapa6/bordes.json")
tr = cfg7["entrenamiento"]
add("M03", "redes", "entrenamiento", f"lote {tr['batch']}, AdamW {tr['lr']:g} / {tr['weight_decay']:g}, recorte {tr['clip_norm']:g}, "
    f"hasta {tr['max_epochs']} épocas, paciencia {tr['patience']}", "configuración común a todas las redes", "paralelo/etapa7/config.json")
ar = cfg7["arquitecturas"]
add("M04", "redes", "arquitecturas", f"CNN de {len(ar['cnn']['dilations'])} bloques, ancho {ar['cnn']['width']}, dropout {ar['cnn']['dropout']}; "
    f"BiLSTM de {ar['bilstm']['layers']} capas × {ar['bilstm']['hidden']}, dropout {ar['bilstm']['dropout']}",
    "dilataciones " + ", ".join(map(str, ar["cnn"]["dilations"])), "paralelo/etapa7/config.json")
seeds = sorted({v["seed"] for v in cfg7["corridas"].values()})
mins = [v["minutes"] for v in cfg7["corridas"].values()]
add("M07", "redes", "tiempo de entrenamiento por corrida en GPU", f"{min(mins):.1f} a {max(mins):.1f} min",
    "6 corridas de la comparación de arquitecturas", "paralelo/etapa7/config.json")
add("M05", "redes", "semillas por arquitectura", f"{len(seeds)}", "la semilla 0 de cada arquitectura se fijó antes como candidata",
    "paralelo/etapa7/config.json")
ctl = load("paralelo/etapa7/comparacion/control/config_control.json")
add("M06", "redes", "parámetros de la CNN sin contexto", f"{ctl['parametros']:,}", "misma CNN con filtros de tamaño 1",
    "paralelo/etapa7/comparacion/control/config_control.json")

# Modelos de referencia, validación cruzada en los 96 pozos (Etapa 5)
t5 = load("paralelo/etapa5/tabla_comparativa.csv")
cv = t5[t5.conjunto == "validacion_cruzada_96"].set_index("modelo")
for cid, m, name in [("R01", "logreg-sin-contexto", "regresión logística"),
                     ("R02", "constante", "constante (siempre lutita)"),
                     ("R03", "hmm-a-hibrido", "Markov oculto A"),
                     ("R04", "hmm-b-posterior", "Markov oculto B")]:
    r = cv.loc[m]
    add(cid, "referencia_cv96", f"{name}, validación cruzada", score(r.score_pozo, r.ic_lo, r.ic_hi),
        PUNTAJE + "; IC 95% bootstrap por pozo", "paralelo/etapa5/tabla_comparativa.csv", r.score_pozo)
d = cv.loc["logreg-sin-contexto"].score_pozo - cv.loc["constante"].score_pozo
add("R05", "referencia_cv96", "logística − constante, validación cruzada", f"{d:+.2f}",
    "diferencia de medias por pozo (aritmética de R01 y R02)", "paralelo/etapa5/tabla_comparativa.csv", d)

dec5 = load("paralelo/etapa5/analisis_error/descomposicion.csv")
lg = dec5[dec5.modelo == "logística"].set_index("real")
cols = [c for c in lg.columns if c != "modelo"]
cont = ["Ss", "SsSh", "Sh"]
frac = lg.loc[cont, cont].to_numpy().sum() / lg[cols].to_numpy().sum()
add("R06", "referencia_cv96", "error de la logística en el continuo arena–arena arcillosa–lutita",
    pct(frac, 1), "fracción del puntaje perdido entre Ss, SsSh y Sh",
    "paralelo/etapa5/analisis_error/descomposicion.csv", frac)

# Pliegue 0 (diseño, Etapa 7)
t7 = load("paralelo/etapa7/comparacion/tabla_comparativa.csv")
p0 = t7[t7.conjunto == "pliegue0_20"].set_index("modelo")
for cid, m, name in [("P01", "cnn_s0", "CNN con contexto (cnn_s0)"),
                     ("P02", "bilstm_s0", "BiLSTM (bilstm_s0)"),
                     ("P03", "cnn_r1_s0", "CNN sin contexto (cnn_r1_s0)"),
                     ("P04", "logreg-sin-contexto", "regresión logística"),
                     ("P05", "constante", "constante")]:
    r = p0.loc[m]
    add(cid, "pliegue0", f"{name}, pliegue 0", score(r.score_pozo, r.ic_lo, r.ic_hi),
        PUNTAJE + "; 20 pozos", "paralelo/etapa7/comparacion/tabla_comparativa.csv", r.score_pozo)
add("P06", "pliegue0", "F1 macro de cnn_s0, pliegue 0", f"{p0.loc['cnn_s0'].f1_macro:.3f}",
    "promedio del F1 de las clases; de 0 a 1, más alto es mejor",
    "paralelo/etapa7/comparacion/tabla_comparativa.csv", p0.loc["cnn_s0"].f1_macro)

c7 = load("paralelo/etapa7/comparacion/contrastes.json")["contrastes"]
for cid, k, name in [("P07", "cnn_s0 - logistica", "cnn_s0 − logística"),
                     ("P08", "bilstm_s0 - logistica", "bilstm_s0 − logística"),
                     ("P09", "cnn_s0 - constante", "cnn_s0 − constante"),
                     ("P10", "cnn_media - cnn_r1_media", "CNN con contexto − CNN sin contexto (medias de 3 semillas)"),
                     ("P11", "cnn_r1_media - logistica", "CNN sin contexto − logística (medias de 3 semillas)"),
                     ("P12", "cnn_media - bilstm_media", "CNN − BiLSTM (medias de 3 semillas)")]:
    add(cid, "pliegue0", f"{name}, pliegue 0", contrast(c7[k], 20), DIF,
        "paralelo/etapa7/comparacion/contrastes.json", c7[k]["diferencia"])

ca = load("paralelo/etapa7/hiperparametros/contraste_alfa.json")["contrastes"]["cnn"]
add("P13", "pliegue0", "peso por clase α = 0.5 − α = 0 (CNN)", contrast(ca, 20), DIF + "; no se adoptó",
    "paralelo/etapa7/hiperparametros/contraste_alfa.json", ca["diferencia"])
cp = load("paralelo/etapa7/penalizacion/contraste_con_sin.json")["contrastes"]["cnn"]
add("P14", "pliegue0", "pérdida con penalización − sin penalización (CNN)", contrast(cp, 20),
    DIF + "; no se adoptó", "paralelo/etapa7/penalizacion/contraste_con_sin.json", cp["diferencia"])

f1 = {m: p0.loc[[f"cnn_s{i}" if m == "a0" else f"cnn_a05_s{i}" for i in range(3)]].f1_macro.mean() for m in ("a0", "a05")}
add("P15", "pliegue0", "F1 macro de la CNN con α = 0 y α = 0.5 (media de 3 semillas)", f"{f1['a0']:.3f} y {f1['a05']:.3f}",
    "el peso por clase mejora las clases raras sin mejorar el puntaje", "paralelo/etapa7/comparacion/tabla_comparativa.csv")
sw = load("paralelo/etapa7/hiperparametros/sensibilidad_W.json")["contrastes"]
lo = min(c["ic95"][0] for c in sw.values()); hi = max(c["ic95"][1] for c in sw.values())
add("P16", "pliegue0", "sensibilidad de W (231 y 471 filas) frente a 339, CNN y BiLSTM",
    f"{min(c['diferencia'] for c in sw.values()):+.4f} a {max(c['diferencia'] for c in sw.values()):+.4f}; ninguna real",
    f"4 diferencias, IC entre {lo:.3f} y {hi:.3f}", "paralelo/etapa7/hiperparametros/sensibilidad_W.json")

met = src("equipo/metricas.py").read_text(encoding="utf-8")
n_boot = int([l for l in met.splitlines() if l.startswith("N_BOOT")][0].split("=")[1])
add("V01", "evaluacion", "remuestreos bootstrap por pozo", f"{n_boot:,}", "IC 95% por percentiles", "equipo/metricas.py")
import numpy as np
pen = np.load(src("equipo/penalty_matrix.npy"))
add("V03", "evaluacion", "costo de confundir arenisca con arenisca arcillosa, con lutita y con sal",
    f"{pen[0, 1]:g}, {pen[0, 2]:g} y {pen[0, 7]:g} (máximo de la matriz {pen.max():g})",
    "matriz de penalización de FORCE 2020; el puntaje es el costo promedio con signo negativo", "equipo/penalty_matrix.npy")
sub = [0, 1, 2, 7]
add("V04", "evaluacion", "submatriz de penalización: arenisca, arenisca arcillosa, lutita y sal",
    "; ".join(" ".join(f"{pen[i, j]:g}" for j in sub) for i in sub), "filas y columnas en ese orden",
    "equipo/penalty_matrix.npy")
k = load("paralelo/etapa7/comparacion/contrastes.json")["regla"].split("0.05/")[1].split(")")[0]
add("V02", "evaluacion", "contrastes de la familia declarada (Bonferroni)", k, "IC al 1 − 0.05/k",
    "paralelo/etapa7/comparacion/contrastes.json")

# Etapa 8, sobre cnn_s0 en el pliegue 0
cs = load("paralelo/etapa8/suavizado/contrastes_suavizado.json")["contrastes"]["1 hsmm(cnn_s0) - cnn_s0"]
add("I01", "etapa8", "suavizado semi-Markov − salida cruda (cnn_s0)",
    f"{cs['diferencia']:.3f} (empate en {cs['empates']} de 20)",
    "el criterio sin etiqueta eligió no suavizar (λ = ∞); no se adoptó",
    "paralelo/etapa8/suavizado/contrastes_suavizado.json", cs["diferencia"])
cal = load("paralelo/etapa8/calibracion/calibracion.json")["salidas"]["cnn_s0"]
add("I02", "etapa8", "error de calibración (ECE) de cnn_s0", f"{cal['ece_top']:.3f}",
    "distancia media entre confianza y acierto; 0 es perfecto; no se recalibró (T = 1)",
    "paralelo/etapa8/calibracion/calibracion.json", cal["ece_top"])

dec8 = load("paralelo/etapa8/analisis_error/descomposicion.csv")
c8 = dec8[dec8.modelo == "cnn_s0"]
cont8 = c8[c8.real.isin(cont) & c8.predicha.isin(cont)].pct.sum() / 100
sssh = c8[((c8.real == "SsSh") & (c8.predicha == "Sh")) | ((c8.real == "Sh") & (c8.predicha == "SsSh"))].pct.sum() / 100
add("I03", "etapa8", "error de cnn_s0 en el continuo Ss–SsSh–Sh", pct(cont8),
    "fracción del puntaje perdido", "paralelo/etapa8/analisis_error/descomposicion.csv", cont8)
add("I04", "etapa8", "error de cnn_s0 entre arena arcillosa y lutita (ambos sentidos)", pct(sssh),
    "fracción del puntaje perdido", "paralelo/etapa8/analisis_error/descomposicion.csv", sssh)

tip = load("paralelo/etapa8/analisis_error/tipologia.csv").set_index("modelo")
t = tip.loc["cnn_s0"]
add("I05", "etapa8", "tipología del error de cnn_s0 (delgada / contacto / espuria / sostenida)",
    f"{t.delgada:.0f} / {t.contacto:.0f} / {t.espuria:.0f} / {t.sostenida:.0f}%",
    "capa delgada perdida, contacto corrido, capa espuria, confusión sostenida",
    "paralelo/etapa8/analisis_error/tipologia.csv")
gain = tip.loc["logistica"].perdida - t.perdida
share = (tip.loc["logistica"].sostenida_abs - t.sostenida_abs) / gain
add("I06", "etapa8", "parte de la ventaja de cnn_s0 sobre la logística que está en la confusión sostenida",
    pct(share), "aritmética sobre las columnas absolutas de la tipología",
    "paralelo/etapa8/analisis_error/tipologia.csv", share)

vc = load("paralelo/etapa8/calibracion/validacion_confianza.json")["validacion"]["cnn_s0"]
add("I09", "etapa8", "costo del error encontrado al revisar el 20% del espesor menos confiable", f"{100 * vc['costo_en_10_20_30pct_espesor'][1]:.0f}%",
    "cnn_s0, pliegue 0; revisar al azar encontraría el 20%", "paralelo/etapa8/calibracion/validacion_confianza.json")
lv = vc["niveles"]["baja"]
add("I10", "etapa8", "capas de confianza baja: espesor y costo del error", f"{100 * lv['frac_espesor']:.0f}% y {100 * lv['frac_costo_error']:.0f}%",
    "cnn_s0, pliegue 0", "paralelo/etapa8/calibracion/validacion_confianza.json")
sep = load("paralelo/etapa8/analisis_error/separabilidad_pliegues1-4.csv").set_index("par")
add("I11", "etapa8", "separabilidad por la mejor curva: SsSh–Sh y Ss–Sh",
    f"AUC {sep.loc['SsSh->Sh', 'auc_mejor']:.2f} ({sep.loc['SsSh->Sh', 'mejor_curva']}) y {sep.loc['Ss->Sh', 'auc_mejor']:.2f} ({sep.loc['Ss->Sh', 'mejor_curva']})",
    "área bajo la curva ROC de una sola curva, etiqueta de los pliegues 1–4", "paralelo/etapa8/analisis_error/separabilidad_pliegues1-4.csv")
add("I12", "etapa8", "costo de las capas espurias: CNN sin contexto y con contexto (medias)",
    f"{tip.loc['cnn_r1_media'].espuria_abs:.3f} y {tip.loc['cnn_media'].espuria_abs:.3f}",
    "el contexto reduce las capas cortas inventadas", "paralelo/etapa8/analisis_error/tipologia.csv")
opt = load("paralelo/etapa7/comparacion/optimismo_parada.json")["por_corrida"]["cnn_s0"]
add("I13", "etapa8", "optimismo de la parada temprana en cnn_s0", f"{opt['optimismo']:.3f}",
    f"mejor época {opt['mejor_epoca']} de {opt['epocas']}; puntaje con la época elegida por las otras semillas",
    "paralelo/etapa7/comparacion/optimismo_parada.json", opt["optimismo"])

oc = load("paralelo/etapa8/saliencia/contrastes_oclusion.json")["contrastes"]
add("I07", "etapa8", "ocluir NPHI (cnn_s0)", contrast(oc["NPHI"], 20),
    "cambio del puntaje al quitar la curva; negativo = la curva ayuda",
    "paralelo/etapa8/saliencia/contrastes_oclusion.json", oc["NPHI"]["diferencia"])
add("I08", "etapa8", "ocluir PEF (cnn_s0)", contrast(oc["PEF_log10"], 19),
    "cambio del puntaje al quitar la curva; negativo = la curva ayuda",
    "paralelo/etapa8/saliencia/contrastes_oclusion.json", oc["PEF_log10"]["diferencia"])

# Prueba (uso único, 2026-11-30 09:05)
res = load("resultados_prueba.json")
de = res["descriptivo"]
for cid, m, name in [("T01", "cnn_s0", "CNN con contexto (cnn_s0)"),
                     ("T02", "bilstm_s0", "BiLSTM (bilstm_s0)"),
                     ("T03", "cnn_r1_s0", "CNN sin contexto (cnn_r1_s0)"),
                     ("T04", "logistica", "regresión logística"),
                     ("T05", "constante", "constante")]:
    r = de[m]
    add(cid, "prueba", f"{name}, prueba", score(r["score_pozo"], r["ic_lo"], r["ic_hi"]),
        PUNTAJE + "; 22 pozos no vistos", "resultados_prueba.json", r["score_pozo"])
for cid, k, name in [("T06", "cnn_s0 - logistica", "cnn_s0 − logística"),
                     ("T07", "cnn_s0 - constante", "cnn_s0 − constante"),
                     ("T08", "cnn_s0 - cnn_r1_s0", "cnn_s0 − CNN sin contexto")]:
    add(cid, "prueba", f"{name}, prueba", contrast(res["contrastes"][k], 22), DIF + "; contraste declarado",
        "resultados_prueba.json", res["contrastes"][k]["diferencia"])
for cid, m in [("T09", "cnn_s0"), ("T10", "logistica")]:
    add(cid, "prueba", f"F1 macro de {m}, prueba", f"{de[m]['f1_macro']:.3f}",
        "promedio del F1 de las clases; de 0 a 1, más alto es mejor", "resultados_prueba.json",
        de[m]["f1_macro"])
for cid, m in [("T18", "bilstm_s0"), ("T19", "cnn_r1_s0"), ("T20", "constante")]:
    add(cid, "prueba", f"F1 macro de {m}, prueba", f"{de[m]['f1_macro']:.3f}",
        "promedio del F1 de las clases; de 0 a 1, más alto es mejor", "resultados_prueba.json", de[m]["f1_macro"])
for cid, m in [("T11", "cnn_s0"), ("T12", "logistica"), ("T21", "constante")]:
    add(cid, "prueba", f"caída pliegue 0 → prueba, {m}",
        f"{res['pliegue0'][m]:.3f} → {de[m]['score_pozo']:.3f} ({res['brecha'][m]:+.3f})",
        "brecha entre pozos usados en el diseño y pozos no vistos", "resultados_prueba.json",
        res["brecha"][m])
cc = res["confianza_capas"]["proporcion_filas"]
add("T13", "prueba", "filas por nivel de confianza, prueba (alta / media / baja)",
    " / ".join(pct(cc[n]["prueba"]) for n in ("alta", "media", "baja")),
    "proporción de filas en capas predichas con pureza esperada ≥ 0.80, ≥ 0.60, < 0.60",
    "resultados_prueba.json")
add("T14", "prueba", "filas por nivel de confianza, pliegue 0 (alta / media / baja)",
    " / ".join(pct(cc[n]["pliegue0"]) for n in ("alta", "media", "baja")),
    "misma medida que T13, calculada igual", "resultados_prueba.json")
add("T15", "prueba", "capas predichas por cnn_s0 en la prueba", f"{res['confianza_capas']['capas']:,}",
    "rachas de la misma clase dentro de un sub-tramo", "resultados_prueba.json")
ok = sum(res["predicciones"].values())
add("T16", "prueba", "predicciones prerregistradas cumplidas", f"{ok} de {len(res['predicciones'])}",
    "falla P6", "resultados_prueba.json")
add("T17", "prueba", "alarmas de fuga activadas", "0 de 3" if not res["alarmas"]["alguna"] else "revisar",
    "resultado demasiado bueno frente a umbrales prerregistrados", "resultados_prueba.json")

# AWS (Etapa 9): no hay archivo de salida en el repositorio; la fuente es el registro de ejecución
AWS_DOC = "docs/paralelo/etapa9-aws.md"
doc = src(AWS_DOC).read_text(encoding="utf-8")
for cid, cifra, valor, texto, mide in [
    ("A01", "reproducción en CPU (SageMaker) de las predicciones de prueba hechas en GPU",
     "concordancia 1.0; diferencia máxima de probabilidad 5.4e-7", "concordancia de `y_pred` 1.0 y máx. |Δp| 5.4e-7",
     "fracción de filas con la misma clase y mayor diferencia de probabilidad"),
    ("A02", "reevaluación de cnn_s0 en el pliegue 0 dentro del pipeline", "-0.6365736464803491",
     "**−0.6365736464803491**", "igual a P01 con todos los decimales"),
    ("A03", "sub-tramos generados por el flujo de datos (raw → features)", "296", "296 sub-tramos",
     "tramos continuos de pozo listos para el modelo"),
    ("A04", "versión registrada del modelo", "force2020-litofacies/1 (aprobada)", "`force2020-litofacies/1`",
     "Model Registry de SageMaker, sin endpoint"),
    ("A05", "costo del Learner Lab", "USD 0 de 50", "USD 0 de 50 usados", "crédito consumido al cierre"),
    ("A06", "alerta de monitoreo por confianza baja", "más de 40% del espesor de un pozo", "Alerta si un pozo pasa de 40%",
     "umbral del plan de monitoreo aprobado"),
    ("A07", "criterio de reentrenamiento", "al menos 10 pozos etiquetados nuevos", "(al menos 10, del orden de un pliegue)",
     "del orden de un pliegue; el candidato pasa la misma compuerta"),
    ("A08", "objetos en el bucket al cierre", "142", "(142 objetos;", "inventario de cierre, sin recursos con costo por hora"),
]:
    assert texto in doc, cid
    add(cid, "aws", cifra, valor, mide + " (registro de ejecución, no archivo de salida)", AWS_DOC)

OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "cifras_finales.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

lines = []
grupo = None
for r in rows:
    if r["grupo"] != grupo:
        grupo = r["grupo"]
        lines += ["", f"### {grupo}", "", "| id | cifra | valor | qué mide | fuente | huella |", "|---|---|---|---|---|---|"]
    lines.append(f"| {r['id']} | {r['cifra']} | {r['valor']} | {r['mide']} | `{r['fuente']}` | `{r['huella']}` |")
(OUT / "cifras_finales.md").write_text(HEADER + "\n".join(lines) + "\n", encoding="utf-8")
print(len(rows), "cifras")
