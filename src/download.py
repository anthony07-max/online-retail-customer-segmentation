"""Download the UCI Online Retail II dataset (id 502, CC BY 4.0) into data/raw/.

Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
"""
import zipfile
from pathlib import Path
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    xlsx = RAW / "online_retail_II.xlsx"
    if xlsx.exists():
        print("already downloaded:", xlsx)
        return
    zpath = RAW / "online_retail_ii.zip"
    with requests.get(URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(zpath, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    with zipfile.ZipFile(zpath) as z:
        print(z.namelist())
        z.extractall(RAW)
    print("saved", [p.name for p in RAW.iterdir()])


if __name__ == "__main__":
    main()
