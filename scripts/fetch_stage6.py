"""Stage 6: download the digitised data of Kim et al. (figshare 23828004) into data/stage6/raw.

Only experiments 1-18 and the calibration files, about 480 MB. Checks size and MD5; skips finished files.
"""
import argparse
import hashlib
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "stage6" / "raw"
RECORD = "https://api.figshare.com/v2/articles/23828004"
WANTED = re.compile(r"Exp([1-9]|1[0-8])\.mat|SPAM[123]\.mat|RabiFrequencyCalibration\.mat|xxyy_init\.mat|trap_depth\.mat")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def get(item):
    path = RAW / item["name"]
    if not (path.exists() and md5(path) == item["computed_md5"]):
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(item["download_url"], part)
        if part.stat().st_size != item["size"] or md5(part) != item["computed_md5"]:
            raise RuntimeError(f"{item['name']}: size or checksum differs")
        part.rename(path)
    return item["name"]


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD, timeout=60) as r:
        items = [x for x in json.load(r)["files"] if WANTED.fullmatch(x["name"])]
    with ThreadPoolExecutor(4) as pool:
        for name in pool.map(get, items):
            print("ok", name, flush=True)
    print(len(items), "files,", round(sum(x["size"] for x in items) / 1e6), "MB")
