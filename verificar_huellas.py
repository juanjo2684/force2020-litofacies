"""Verifica las huellas SHA-256 de los archivos del repositorio contra sus manifiestos.

Uso: python verificar_huellas.py
Solo usa la biblioteca estándar. Revisa la partición y la matriz de penalización
(manifiesto_datos.json y equipo/manifiesto_equipo.json) y los productos de las
Etapas 5 a 8 (paralelo/huellas.json). Los datos que viven en Drive no se revisan aquí.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


checks = []
data = json.loads((ROOT / "manifiesto_datos.json").read_text(encoding="utf-8"))
team = json.loads((ROOT / "equipo/manifiesto_equipo.json").read_text(encoding="utf-8"))
checks += [
    ("etapa4_particion.csv", data["etapa4_particion"]["sha256"]),
    ("equipo/etapa4_particion.csv", team["particion_sha256"]),
    ("equipo/penalty_matrix.npy", data["etapa4_metricas"]["sha256"]),
    ("equipo/penalty_matrix.npy", team["penalizacion_sha256"]),
]
for rel, expected in json.loads((ROOT / "paralelo/huellas.json").read_text(encoding="utf-8")).items():
    checks.append(("paralelo/" + rel, expected))

missing, wrong = [], []
for rel, expected in checks:
    path = ROOT / rel
    if not path.exists():
        missing.append(rel)
    elif sha256(path) != expected:
        wrong.append(rel)

ok = len(checks) - len(missing) - len(wrong)
print(f"{ok} de {len(checks)} huellas coinciden")
for rel in missing:
    print("falta:", rel)
for rel in wrong:
    print("no coincide:", rel)
sys.exit(1 if wrong else 0)
