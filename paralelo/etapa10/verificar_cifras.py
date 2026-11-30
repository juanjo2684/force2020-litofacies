"""Revisión cruzada: busca cada número de un texto en cifras_finales.csv (y, para los anexos, en las salidas del notebook).

Uso: python verificar_cifras.py <raiz_repo> <archivo.pdf|archivo.md|archivo.txt> [--anexos]
Imprime los números que no aparecen en ninguna fuente. No decide nada: la lista se revisa a mano.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
TARGET = Path(sys.argv[2])
WITH_ANNEX = "--anexos" in sys.argv

NUM = re.compile(r"(?<![\w.])[-−+]?\d{1,3}(?:[   ,]\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.])[-−+]?\d+(?:\.\d+)?(?![\w])")


def norm(tok):
    t = tok.replace("−", "-").replace(" ", "").replace(" ", "").replace(" ", "").replace(",", "")
    return t.lstrip("+")


def variants(x):
    out = {x, x.lstrip("-")}
    try:
        v = float(x)
    except ValueError:
        return out
    for d in range(0, 5):
        out.add(f"{v:.{d}f}")
        out.add(f"{abs(v):.{d}f}")
        out.add(f"{100 * v:.{d}f}")
        out.add(f"{abs(100 * v):.{d}f}")
    return out


def source_numbers():
    nums = set()
    for r in csv.DictReader(open(ROOT / "paralelo/etapa10/cifras_finales.csv", encoding="utf-8")):
        for field in (r["valor"], r["cifra"], r["mide"]):
            for tok in NUM.findall(field):
                nums |= variants(norm(tok))
        if r["exacto"]:
            nums |= variants(r["exacto"])
    return nums


def notebook_numbers():
    nb = json.loads((ROOT / "paralelo/notebook/Proyecto_Integrador_II.ipynb").read_text(encoding="utf-8"))
    nums = set()
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            text = "".join(o.get("text", [])) if "text" in o else "".join(o.get("data", {}).get("text/plain", []))
            for tok in NUM.findall(text):
                nums |= variants(norm(tok))
    return nums


def read_text(path):
    if path.suffix == ".pdf":
        import pypdf
        return "\n".join(p.extract_text() for p in pypdf.PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


text = read_text(TARGET)
if TARGET.suffix == ".pdf":
    body, _, rest = text.partition("\nReferencias\n")
    body = body.split("Glosario", 1)[-1]  # sin portada ni índice
    annex = rest.split("\nA. Detalle de los datos", 1)[-1] if WITH_ANNEX else ""
else:
    body, annex = text, ""

known = source_numbers()
# números que no son datos: secciones citadas, el año, SHA-256, el centinela -999 y el ejemplo 5.7 del libro guía
headings = set(re.findall(r"^(\d+(?:\.\d+)+)\.?\s+[A-ZÁÉÍÓÚ]", text, re.M))
known |= headings | {"2026", "256", "-999", "999", "5.7"}
missing = {}
for tok in NUM.findall(body):
    n = norm(tok)
    if n not in known:
        missing.setdefault(n, 0)
        missing[n] += 1
print(f"cuerpo: {len(missing)} números sin fuente en cifras_finales")
for n, k in sorted(missing.items(), key=lambda t: (len(t[0]), t[0])):
    print(f"  {n} ({k})")

if annex:
    known_nb = known | notebook_numbers()
    miss_annex = sorted({norm(t) for t in NUM.findall(annex)} - known_nb, key=lambda t: (len(t), t))
    print(f"anexos: {len(miss_annex)} números sin fuente en cifras_finales ni en las salidas del notebook")
    print("  " + " ".join(miss_annex))
