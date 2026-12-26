#!/usr/bin/env python3
"""Download the NHANES files used here (about 1.9 GB) into data/nhanes.

Main source: Kaggle nguyenvy/nhanes-19882018, CC BY 4.0. That copy ends in 2018 and
has no smoking questionnaire after 1994, so those files come straight from CDC.
Everything is git-ignored.
NHANES data-use terms: statistical analysis only, no attempt to identify anyone.
"""
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar.nhanes import COLUMNS, NHANES_DIR   # noqa: E402

URL = "https://www.kaggle.com/api/v1/datasets/download/nguyenvy/nhanes-19882018/"

CDC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
CDC_FILES = [(1999 + 2 * i, "SMQ" + s) for i, s in enumerate(["", "_B", "_C", "_D", "_E", "_F", "_G", "_H", "_I", "_J"])]
CDC_FILES += [(2021, f"{m}_L") for m in ("DEMO", "DIQ", "GHB", "GLU", "BMX", "BPQ", "SMQ")]

(NHANES_DIR / "cdc").mkdir(parents=True, exist_ok=True)
for year, name in CDC_FILES:
    target = NHANES_DIR / "cdc" / f"{name}.xpt"
    if not target.exists():
        print(f"{name}: downloading from CDC")
        with urllib.request.urlopen(CDC.format(year=year, name=name)) as src:
            target.write_bytes(src.read())

# The fasting-sample weights are only needed for the check against CDC figures.
for name in [*COLUMNS, "weights_clean.csv"]:
    target = NHANES_DIR / name
    if target.exists():
        print(f"{name}: already here")
        continue
    part = target.with_suffix(".part")
    print(f"{name}: downloading")
    with urllib.request.urlopen(URL + name) as src, open(part, "wb") as dst:
        shutil.copyfileobj(src, dst)
    if zipfile.is_zipfile(part):
        with zipfile.ZipFile(part) as z, z.open(z.namelist()[0]) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        part.unlink()
    else:
        part.rename(target)
    print(f"  {target.stat().st_size / 1e6:,.0f} MB")
