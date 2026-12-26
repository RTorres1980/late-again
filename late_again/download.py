"""Download the public Form 5500-SF files. python -m late_again.download --data data"""

import argparse
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from .data import URL, zip_path


def fetch(year, folder, tries=4):
    target = zip_path(folder, year)
    if target.exists() and zipfile.is_zipfile(target):
        print(f"{year}: already here")
        return
    part = target.with_suffix(".part")
    for n in range(tries):
        try:
            req = urllib.request.Request(URL.format(y=year), headers={"User-Agent": "late-again (public research)"})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            if not zipfile.is_zipfile(part):
                raise OSError("the server did not return a zip file")
            part.rename(target)
            print(f"{year}: {target.stat().st_size / 1e6:.0f} MB")
            return
        except OSError as e:
            print(f"{year}: attempt {n + 1} failed: {e}")
            if n == tries - 1:
                raise
            time.sleep(10 * (n + 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024])
    a = ap.parse_args()
    Path(a.data).mkdir(parents=True, exist_ok=True)
    for year in a.years:
        fetch(year, a.data)
