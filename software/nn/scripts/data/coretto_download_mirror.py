#!/usr/bin/env python3
"""Download the public copy of the Coretto EEG (Zenodo record 19502780), which coretto_verify_mirror.py compares the base with.

WHY. The authors' own link asks for a sign-in, and the base has to be checked against files it was not made from. Zenodo
holds the EEG half (15 zips, one per volunteer, 1.8 GB in all; no audio). Each file is checked against the MD5 that Zenodo
lists for it; one that is already here and matches is not fetched again, so an interrupted download goes on.

Exit status 1 when a file is missing from the record or does not match.

Usage (from software/nn):
    python3 scripts/data/coretto_download_mirror.py        # -> <databases>/coretto_zenodo/S01.zip ... S15.zip
with <databases> = ~/Documentos/academico/UNESP/doutorado/databases.
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from databases_dir import in_databases  # noqa: E402

RECORD = "https://zenodo.org/api/records/19502780"
WANTED = [f"S{n:02d}.zip" for n in range(1, 16)]
UA = {"User-Agent": "thesis-dataset-fetch/1.0"}


def md5(path):
    digest = hashlib.md5()  # noqa: S324 -- the sum Zenodo publishes
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, path, size):
    """Download to a name of its own, so that a stopped download never looks whole."""
    partial, done, told = f"{path}.partial", 0, -1
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as answer, open(partial, "wb") as f:
        for block in iter(lambda: answer.read(1 << 20), b""):
            f.write(block)
            done += len(block)
            if done * 4 // size > told:
                told = done * 4 // size
                print(f"  {100 * done // size:3d} %", flush=True)
    return partial


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=in_databases("coretto_zenodo"), help="(default: %(default)s)")
    args = ap.parse_args()
    with urllib.request.urlopen(urllib.request.Request(RECORD, headers=UA), timeout=120) as answer:
        listed = {f["key"]: f for f in json.load(answer)["files"]}
    gone = [name for name in WANTED if name not in listed]
    if gone:
        sys.exit(f"REFUSED: {RECORD} no longer lists {', '.join(gone)}")
    os.makedirs(args.dest, exist_ok=True)
    for number, name in enumerate(WANTED, 1):
        entry, path = listed[name], os.path.join(args.dest, name)
        wanted = entry["checksum"].removeprefix("md5:")
        if os.path.exists(path) and md5(path) == wanted:
            print(f"[{number}/15] {name}: already here", flush=True)
            continue
        print(f"[{number}/15] {name}: {entry['size'] / 1e6:.0f} MB", flush=True)
        partial = fetch(entry["links"]["self"], path, entry["size"])
        if md5(partial) != wanted:
            sys.exit(f"FAILED: {name} arrived different from what Zenodo lists; run this again")
        os.replace(partial, path)
    print(f"OK: 15 files in {args.dest}")


if __name__ == "__main__":
    try:
        main()
    except (urllib.error.URLError, TimeoutError) as error:
        sys.exit(f"FAILED: Zenodo did not answer ({error}). What was downloaded stays; run this again.")
