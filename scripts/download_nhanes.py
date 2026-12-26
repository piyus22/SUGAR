#!/usr/bin/env python3
"""Download the NHANES modules used here (about 1.9 GB) into data/nhanes.

Source: Kaggle nguyenvy/nhanes-19882018, CC BY 4.0. The files are git-ignored.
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

NHANES_DIR.mkdir(parents=True, exist_ok=True)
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
