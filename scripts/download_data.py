"""Resumable downloads for every real dataset / pretrained model VoxWear uses.

    python scripts/download_data.py --hagrid          # HaGRIDv2 annotations + landmarks (719 MB)
    python scripts/download_data.py --hagrid-images 6 # a few real HaGRID test images per class
                                                      # (pulled out of the 40 GB zips with HTTP
                                                      #  range requests, no full download)
    python scripts/download_data.py --librispeech     # LibriSpeech test-clean (347 MB)
    python scripts/download_data.py --coco128         # Ultralytics coco128 detection set (7 MB)
    python scripts/download_data.py --all

Downloads resume with HTTP Range after interruption and are verified against the
server's Content-Length.  Nothing here needs credentials.
"""
import argparse
import json
import os
import sys
import tarfile
import time
import urllib.request
import zipfile

HAGRID = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2"
HAGRID_V1 = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid/hagrid_dataset_new_554800/hagrid_dataset"
HAGRID_ANN = f"{HAGRID}/annotations_with_landmarks/annotations.zip"
V2_CLASSES = {"grabbing", "grip", "hand_heart", "hand_heart2", "holy", "little_finger", "middle_finger",
              "no_gesture", "one", "point", "rock", "take_picture", "three3", "three_gun",
              "thumb_index", "thumb_index2", "timeout", "xsign"}
LIBRISPEECH = "https://www.openslr.org/resources/12/test-clean.tar.gz"
COCO128 = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def http_download(url: str, dest: str, retries: int = 8, chunk: int = 1 << 20) -> str:
    """Resumable download (HTTP Range) with retries and size check."""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    total = None
    for attempt in range(retries):
        try:
            have = os.path.getsize(dest) if os.path.exists(dest) else 0
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 200 and have:          # server ignored Range -> restart
                    have = 0
                length = r.headers.get("Content-Length")
                total = (have + int(length)) if length else None
                if total is not None and have >= total:
                    return dest
                with open(dest, "ab" if have else "wb") as f:
                    done, t0 = have, time.time()
                    while True:
                        buf = r.read(chunk)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total and time.time() - t0 > 10:
                            print(f"  {os.path.basename(dest)}: {done / total:6.1%}", flush=True)
                            t0 = time.time()
            if total is None or os.path.getsize(dest) >= total:
                return dest
        except urllib.error.HTTPError as e:
            if e.code == 416:                         # already complete
                return dest
            print(f"  retry {attempt + 1}: {e}", flush=True)
        except Exception as e:                        # network hiccup -> resume
            print(f"  retry {attempt + 1}: {e}", flush=True)
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"failed to download {url}")


def hagrid(root: str):
    z = http_download(HAGRID_ANN, os.path.join(root, "hagrid", "annotations.zip"))
    out = os.path.join(root, "hagrid")
    if not os.path.isdir(os.path.join(out, "annotations", "test")):
        print("Extracting annotations ...")
        zipfile.ZipFile(z).extractall(out)
    print("HaGRID annotations ready at", os.path.join(out, "annotations"))


def hagrid_images(root: str, per_class: int, classes=None):
    """Fetch a few real *test-split* images per class straight out of the remote zips."""
    from remotezip import RemoteZip
    ann_dir = os.path.join(root, "hagrid", "annotations", "test")
    out = os.path.join(root, "hagrid", "images")
    os.makedirs(out, exist_ok=True)
    classes = classes or sorted(f[:-5] for f in os.listdir(ann_dir)
                                if f.endswith(".json") and not f.startswith("."))
    manifest_path = os.path.join(out, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    for c in classes:
        ann = json.load(open(os.path.join(ann_dir, f"{c}.json")))
        have = [k for k, v in manifest.items() if v["class"] == c]
        if len(have) >= per_class:
            continue
        base = HAGRID if c in V2_CLASSES else HAGRID_V1
        url = f"{base}/hagrid_v2_zip/{c}.zip" if c in V2_CLASSES else f"{base}/{c}.zip"
        try:
            with RemoteZip(url, timeout=120) as rz:
                names = {os.path.splitext(os.path.basename(n))[0]: n for n in rz.namelist()
                         if n.lower().endswith(".jpg")}
                wanted = [k for k in ann if k in names][: per_class * 3]
                got = len(have)
                for k in wanted:
                    if got >= per_class:
                        break
                    if k in manifest:
                        continue
                    dest = os.path.join(out, c, f"{k}.jpg")
                    os.makedirs(os.path.dirname(dest), exist_ok=True)
                    with rz.open(names[k]) as src, open(dest, "wb") as f:
                        f.write(src.read())
                    manifest[k] = {"class": c, "path": os.path.relpath(dest, out), **ann[k]}
                    got += 1
            print(f"  {c}: {got} images", flush=True)
        except Exception as e:
            print(f"  {c}: FAILED ({e})", flush=True)
        json.dump(manifest, open(manifest_path, "w"))
    print(f"HaGRID image subset: {len(manifest)} images in {out}")


def librispeech(root: str):
    t = http_download(LIBRISPEECH, os.path.join(root, "librispeech", "test-clean.tar.gz"))
    out = os.path.join(root, "librispeech")
    if not os.path.isdir(os.path.join(out, "LibriSpeech", "test-clean")):
        print("Extracting LibriSpeech test-clean ...")
        with tarfile.open(t) as tf:
            tf.extractall(out, filter="data")
    print("LibriSpeech ready at", os.path.join(out, "LibriSpeech", "test-clean"))


def coco128(root: str):
    z = http_download(COCO128, os.path.join(root, "coco128.zip"))
    if not os.path.isdir(os.path.join(root, "coco128")):
        zipfile.ZipFile(z).extractall(root)
    print("coco128 ready at", os.path.join(root, "coco128"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--hagrid", action="store_true")
    ap.add_argument("--hagrid-images", type=int, default=0, metavar="N")
    ap.add_argument("--librispeech", action="store_true")
    ap.add_argument("--coco128", action="store_true")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if not any([a.hagrid, a.hagrid_images, a.librispeech, a.coco128, a.all]):
        ap.print_help()
        sys.exit(1)
    if a.hagrid or a.all:
        hagrid(a.root)
    if a.hagrid_images or a.all:
        hagrid_images(a.root, a.hagrid_images or 6)
    if a.librispeech or a.all:
        librispeech(a.root)
    if a.coco128 or a.all:
        coco128(a.root)


if __name__ == "__main__":
    main()
