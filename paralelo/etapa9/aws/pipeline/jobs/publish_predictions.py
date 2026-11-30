import json, shutil
from common import IN, OUT

OUT.mkdir(parents=True, exist_ok=True)
for name in ("predictions.parquet", "prediction_validation.json"):
    shutil.copyfile(next((IN / "validated").rglob(name)), OUT / name)
shutil.copyfile(next((IN / "registration").rglob("registration.json")), OUT / "registration.json")
print(json.loads((OUT / "prediction_validation.json").read_text())["controles"])
