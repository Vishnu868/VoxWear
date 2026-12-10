"""Download the public EgoNRG dataset (CC0) from the Texas Data Repository without an account or API key.

EgoNRG (Regal et al., 2025, doi:10.18738/T8/DC4J0Q): first-person (head-mounted) videos of 12 gestures from
32 participants. Run this on your own computer (the repository's CDN blocks cloud machines):

    pip install requests
    python download_egonrg.py --list                      # folders + sizes, downloads nothing
    python download_egonrg.py --include annotations       # only files whose folder contains "annotations"
    python download_egonrg.py --include annotations videos --out EgoNRG

Downloads are resumable (re-run after an interruption) and MD5-checked. Only public files are fetched.
"""
import argparse
import hashlib
import os
import sys
import time
from collections import defaultdict

import requests

BASE = "https://dataverse.tdl.org"
DOI = "doi:10.18738/T8/DC4J0Q"


def list_files():
    r = requests.get(f"{BASE}/api/datasets/:persistentId/versions/:latest-published/files",
                     params={"persistentId": DOI}, timeout=60)
    r.raise_for_status()
    out = []
    for f in r.json()["data"]:
        d = f["dataFile"]
        out.append({"id": d["id"], "name": d.get("filename", f.get("label")), "dir": f.get("directoryLabel", ""),
                    "size": d.get("filesize", 0), "md5": d.get("md5") or d.get("checksum", {}).get("value"),
                    "restricted": f.get("restricted", False)})
    return out


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(f, out_dir, retries=5):
    dst = os.path.join(out_dir, f["dir"], f["name"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == f["size"]:
        return dst
    tmp = dst + ".part"
    for attempt in range(retries):
        try:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(f"{BASE}/api/access/datafile/{f['id']}", headers=headers, stream=True,
                              timeout=120, allow_redirects=True) as r:
                if r.status_code == 200 and have:          # server ignored Range: start again
                    have = 0
                r.raise_for_status()
                with open(tmp, "ab" if have else "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            break
        except requests.RequestException as e:
            print(f"  retry {attempt + 1}/{retries}: {e}")
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"failed: {f['dir']}/{f['name']}")
    if f["md5"] and md5sum(tmp) != f["md5"]:
        os.remove(tmp)
        raise RuntimeError(f"MD5 mismatch: {f['dir']}/{f['name']} (deleted, re-run to retry)")
    os.replace(tmp, dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print folders and sizes, download nothing")
    ap.add_argument("--include", nargs="*", default=[], help="keep files whose folder/name contains any of these")
    ap.add_argument("--out", default="EgoNRG")
    a = ap.parse_args()

    files = [f for f in list_files() if not f["restricted"]]
    if a.include:
        files = [f for f in files if any(k.lower() in (f["dir"] + "/" + f["name"]).lower() for k in a.include)]
    by_dir = defaultdict(lambda: [0, 0])
    for f in files:
        by_dir[f["dir"] or "(root)"][0] += 1
        by_dir[f["dir"] or "(root)"][1] += f["size"]
    for d in sorted(by_dir):
        print(f"{by_dir[d][1] / 2 ** 30:8.2f} GB  {by_dir[d][0]:5d} files  {d}")
    total = sum(f["size"] for f in files)
    print(f"TOTAL {total / 2 ** 30:.2f} GB in {len(files)} files")
    if a.list:
        return
    done = 0
    for i, f in enumerate(files, 1):
        download(f, a.out)
        done += f["size"]
        print(f"[{i}/{len(files)}] {done / 2 ** 30:.2f}/{total / 2 ** 30:.2f} GB  {f['dir']}/{f['name']}", flush=True)
    print("done ->", os.path.abspath(a.out))


if __name__ == "__main__":
    sys.exit(main())
