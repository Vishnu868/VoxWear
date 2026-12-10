"""HaGRIDv2 annotation JSON -> compact landmark arrays (data/processed/hagrid_landmarks.npz).

Every annotated hand that has 21 MediaPipe landmarks becomes one sample:
    lm      (N, 21, 2) float32   normalised image coords (x, y) from the HaGRID annotation
    label   (N,)       int16     index into `classes`
    split   (N,)       int8      0 = train, 1 = val, 2 = test (official HaGRID split, user-disjoint)
    user    (N,)       int32     index into `users` (hashed subject id)
    image   (N,)       int32     index into `images`
    bbox    (N, 4)     float32   hand box [x, y, w, h] (normalised)
    age / gender / race          per-hand auto-annotated meta from HaGRID

The JSON files are parsed one at a time so peak memory stays < 3 GB.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

SPLITS = {"train": 0, "val": 1, "test": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default="data/raw/hagrid/annotations")
    ap.add_argument("--out", default="data/processed/hagrid_landmarks.npz")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.ann, "*", "*.json")))
    if not files:
        sys.exit(f"No annotation JSON under {args.ann}. Run scripts/download_data.py --hagrid first.")
    classes = sorted({os.path.basename(f)[:-5] for f in files})
    cidx = {c: i for i, c in enumerate(classes)}
    users, images = {}, {}
    genders, races = {}, {}
    cols = {k: [] for k in ["lm", "label", "split", "user", "image", "bbox", "age", "gender", "race"]}
    skipped = 0
    t0 = time.time()
    for k, f in enumerate(files):
        split = os.path.basename(os.path.dirname(f))
        with open(f) as fh:
            d = json.load(fh)
        for img_id, a in d.items():
            u = users.setdefault(a["user_id"], len(users))
            im = images.setdefault(img_id, len(images))
            meta = a.get("meta") or {}
            for j, (lab, lms) in enumerate(zip(a["labels"], a.get("hand_landmarks") or [])):
                if lab not in cidx or lms is None or len(lms) != 21:
                    skipped += 1
                    continue
                cols["lm"].append(np.asarray(lms, dtype=np.float32)[:, :2])
                cols["label"].append(cidx[lab])
                cols["split"].append(SPLITS[split])
                cols["user"].append(u)
                cols["image"].append(im)
                cols["bbox"].append(a["bboxes"][j])
                age = (meta.get("age") or [np.nan] * (j + 1))
                cols["age"].append(age[j] if j < len(age) and age[j] is not None else np.nan)
                g = (meta.get("gender") or [None] * (j + 1))
                r = (meta.get("race") or [None] * (j + 1))
                gv = g[j] if j < len(g) else None
                rv = r[j] if j < len(r) else None
                cols["gender"].append(genders.setdefault(str(gv), len(genders)))
                cols["race"].append(races.setdefault(str(rv), len(races)))
        del d
        print(f"[{k + 1}/{len(files)}] {split}/{os.path.basename(f)}  hands={len(cols['label']):,}  "
              f"{time.time() - t0:.0f}s", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out,
        lm=np.stack(cols["lm"]), label=np.array(cols["label"], np.int16),
        split=np.array(cols["split"], np.int8), user=np.array(cols["user"], np.int32),
        image=np.array(cols["image"], np.int32), bbox=np.array(cols["bbox"], np.float32),
        age=np.array(cols["age"], np.float32), gender=np.array(cols["gender"], np.int8),
        race=np.array(cols["race"], np.int8), classes=np.array(classes),
        gender_names=np.array(list(genders)), race_names=np.array(list(races)),
        image_ids=np.array(list(images)))
    print(f"Saved {args.out}: {len(cols['label']):,} hands, {len(users):,} users, "
          f"{len(images):,} images, skipped {skipped:,}")


if __name__ == "__main__":
    main()
