#!/usr/bin/env python3
"""Download Diabetes 130-US hospitals, 1999-2008 (5 MB) into data/readmission.

UCI Machine Learning Repository dataset 296, CC BY 4.0, from its Kaggle copy.
Source paper: Strack et al., BioMed Research International 2014, 781670.
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sugar.readmission import DATA   # noqa: E402

URL = "https://www.kaggle.com/api/v1/datasets/download/brandao/diabetes"

if DATA.exists():
    print(f"{DATA.name}: already here")
else:
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL) as src:
        archive = zipfile.ZipFile(io.BytesIO(src.read()))
    DATA.write_bytes(archive.read("diabetic_data.csv"))
    print(f"{DATA.name}: {DATA.stat().st_size / 1e6:.0f} MB")
