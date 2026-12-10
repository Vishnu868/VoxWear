"""End-to-end check on REAL camera images: pixels -> MediaPipe Tasks -> classifier.

The main gesture results use HaGRID's pre-computed landmarks.  This script closes the loop
on real HaGRID *test-split* photos (users never seen in training), running today's
MediaPipe HandLandmarker on the pixels, and measures the day / night robustness the
VoxWear design targets:

  fpv_crop        crop around the annotated hand (x2 box) - approximates the close-up
                  first-person view of a wearable camera (hand 1-3 ft from the lens)
  full_frame      the whole FullHD photo (hand often small, third-person view)
  night_vision    VoxWear negative / green night-vision modality of the crop
  low_light       crop darkened (gamma, 15 % gain) + sensor noise
  low_light_enh   low_light followed by the on-device night mode (bilateral denoise + auto
                  gain; chosen on even-indexed images, also reported on the odd half only)

Metrics per condition: hand-detection rate, accuracy when detected, end-to-end accuracy
(missed hand = error), and landmark agreement with the HaGRID annotation.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def crop_box(img, bbox, factor=2.0):
    H, W = img.shape[:2]
    x, y, w, h = bbox
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    s = max(w * W, h * H) * factor
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    return img[y0:y1, x0:x1], (x0, y0, x1 - x0, y1 - y0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/raw/hagrid/images")
    ap.add_argument("--model", default="models/gesture_transformer.pt")
    ap.add_argument("--hand-model", default="models/hand_landmarker.task")
    ap.add_argument("--out", default="results/end_to_end")
    a = ap.parse_args()

    import cv2
    from voxwear.gesture import GesturePredictor, HandTracker
    from voxwear.nightvision import enhance_low_light, low_light, night_vision

    man = json.load(open(os.path.join(a.images, "manifest.json")))
    pred = GesturePredictor(a.model)
    lab = {c: i for i, c in enumerate(pred.labels)}
    tracker = HandTracker(a.hand_model, max_hands=2, min_conf=0.3)
    conds = ["fpv_crop", "full_frame", "night_vision", "low_light", "low_light_enh"]
    rec = {c: {"detected": 0, "correct": 0, "n": 0, "lm_err": []} for c in conds}
    rows, examples = [], []
    for img_idx, (k, m) in enumerate(sorted(man.items())):
        img = cv2.imread(os.path.join(a.images, m["path"]))
        if img is None:
            continue
        H, W = img.shape[:2]
        for j, (label, bbox) in enumerate(zip(m["labels"], m["bboxes"])):
            if label not in lab or label == "no_gesture" and m["class"] != "no_gesture":
                continue
            gt_lm = np.array(m["hand_landmarks"][j]) if m.get("hand_landmarks") and j < len(m["hand_landmarks"]) and m["hand_landmarks"][j] else None
            crop, (x0, y0, cw, ch) = crop_box(img, bbox)
            if crop.size == 0:
                continue
            ll = low_light(crop, seed=len(rows))
            views = {"fpv_crop": (crop, True), "full_frame": (img, False), "night_vision": (night_vision(crop), True),
                     "low_light": (ll, True), "low_light_enh": (enhance_low_light(ll), True)}
            row = {"image": k, "label": label, "heldout_half": img_idx % 2 == 1}
            for c, (v, is_crop) in views.items():
                hands = tracker.detect(v)
                rec[c]["n"] += 1
                if not hands:
                    row[c] = None
                    continue
                # pick the detected hand whose wrist is closest to the annotated box centre
                cands = []
                for lm, _, _ in hands:
                    lm = lm[:, :2].copy()
                    if is_crop:                            # back to full-image normalised coords
                        lm[:, 0] = (lm[:, 0] * cw + x0) / W
                        lm[:, 1] = (lm[:, 1] * ch + y0) / H
                    cands.append(lm)
                bc = np.array([bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2])
                lm = min(cands, key=lambda z: np.linalg.norm(z.mean(0) - bc))
                if np.linalg.norm(lm.mean(0) - bc) > max(bbox[2], bbox[3]):
                    row[c] = None                          # detected some other hand
                    continue
                p = pred.predict_proba(lm)[0]
                g = pred.labels[int(p.argmax())]
                rec[c]["detected"] += 1
                rec[c]["correct"] += int(g == label)
                if gt_lm is not None:
                    scale = np.linalg.norm(gt_lm[9] - gt_lm[0]) + 1e-8
                    rec[c]["lm_err"].append(float(np.linalg.norm(lm - gt_lm, axis=1).mean() / scale))
                row[c] = {"pred": g, "conf": float(p.max())}
            rows.append(row)
            if len(examples) < 12 and row.get("fpv_crop"):
                examples.append((crop.copy(), label, row["fpv_crop"]["pred"], night_vision(crop)))
    tracker.close()
    out = {"_data": {"images": len(man), "hands": len(rows), "classifier": os.path.basename(a.model),
                     "classes_covered": sorted({r["label"] for r in rows})}}
    for c, r in rec.items():
        n, d = r["n"], r["detected"]
        out[c] = {"n": n, "detection_rate": d / n if n else None,
                  "accuracy_when_detected": r["correct"] / d if d else None,
                  "end_to_end_accuracy": r["correct"] / n if n else None,
                  "landmark_error_vs_annotation": float(np.median(r["lm_err"])) if r["lm_err"] else None}
        print(c, out[c], flush=True)
    held = [r for r in rows if r["heldout_half"]]
    for c in ["low_light", "low_light_enh"]:
        det = [r for r in held if r.get(c)]
        out[c]["heldout_half"] = {"n": len(held), "detection_rate": len(det) / max(1, len(held)),
                                  "end_to_end_accuracy": sum(r[c]["pred"] == r["label"] for r in det) / max(1, len(held))}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    json.dump(rows, open(os.path.join(a.out, "per_hand.json"), "w"))
    # example grid figure (RGB crop vs night vision, with predictions)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if examples:
        n = min(6, len(examples))
        fig, ax = plt.subplots(2, n, figsize=(2.4 * n, 5.2))
        for i in range(n):
            crop, label, p, nv = examples[i * len(examples) // n]
            for r, im in enumerate([crop, nv]):
                ax[r, i].imshow(cv2.cvtColor(cv2.resize(im, (224, 224)), cv2.COLOR_BGR2RGB))
                ax[r, i].axis("off")
            ax[0, i].set_title(f"true: {label}\npred: {p}", fontsize=8,
                               color="green" if p == label else "red")
        ax[0, 0].text(-30, 112, "RGB", rotation=90, va="center", fontsize=10)
        ax[1, 0].text(-30, 112, "night vision", rotation=90, va="center", fontsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(a.out, "examples.png"), dpi=130)


if __name__ == "__main__":
    main()
