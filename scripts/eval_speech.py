"""Speech -> text evaluation on real LibriSpeech test-clean (speaker-stratified subset).

    python scripts/eval_speech.py --models tiny.en base.en small.en turbo --n 150

Conditions (all on real recorded speech):
  clean      original audio
  babble5    + babble made of 3 *other* LibriSpeech speakers at 5 dB SNR (crowded room / ward)
  white10    + white noise at 10 dB SNR (fan / machine hiss)
Also measured for the default model: the live VoxWear mode that transcribes independent
3-second buffers (words cut at buffer boundaries hurt WER).

Metrics: WER (Whisper English text normaliser + jiwer), real-time factor (RTF = compute
time / audio duration) on this CPU, model size.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def load_subset(root, n, seed=0):
    import soundfile as sf
    trans = {}
    for f in glob.glob(os.path.join(root, "*", "*", "*.trans.txt")):
        for line in open(f):
            k, t = line.strip().split(" ", 1)
            trans[k] = t
    by_spk = {}
    for k in sorted(trans):
        by_spk.setdefault(k.split("-")[0], []).append(k)
    rng = np.random.default_rng(seed)
    spk = sorted(by_spk)
    picked, i = [], 0
    while len(picked) < n:                     # round-robin over speakers -> stratified
        s = spk[i % len(spk)]
        pool = [k for k in by_spk[s] if k not in picked]
        if pool:
            picked.append(pool[rng.integers(len(pool))])
        i += 1
    items = []
    for k in picked:
        s, c, _ = k.split("-")
        audio, sr = sf.read(os.path.join(root, s, c, f"{k}.flac"), dtype="float32")
        assert sr == 16000
        items.append({"id": k, "speaker": s, "audio": audio, "text": trans[k]})
    return items, trans, by_spk


def add_noise(x, noise, snr_db):
    noise = noise[: len(x)]
    px, pn = np.mean(x ** 2), np.mean(noise ** 2) + 1e-12
    return (x + noise * np.sqrt(px / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def babble_for(item, all_items, rng):
    others = [o for o in all_items if o["speaker"] != item["speaker"]]
    b = np.zeros(len(item["audio"]), np.float32)
    for o in rng.choice(len(others), 3, replace=False):
        a = others[o]["audio"]
        a = np.tile(a, int(np.ceil(len(b) / len(a))))[: len(b)]
        b += a / (np.std(a) + 1e-8)
    return b


def wer(refs, hyps):
    import jiwer
    return float(jiwer.wer(refs, hyps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/librispeech/LibriSpeech/test-clean")
    ap.add_argument("--models", nargs="+", default=["tiny.en", "base.en", "small.en", "turbo"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--conditions", nargs="+", default=["clean", "babble5", "white10"])
    ap.add_argument("--slow-models-conditions", nargs="+", default=["clean", "babble5"],
                    help="conditions for models slower than real time (turbo) to bound CPU time")
    ap.add_argument("--chunk-model", default="base.en")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/speech")
    a = ap.parse_args()

    import torch
    import whisper
    from whisper.normalizers import EnglishTextNormalizer
    torch.set_num_threads(a.threads)
    norm = EnglishTextNormalizer()
    items, _, _ = load_subset(a.root, a.n)
    dur = sum(len(i["audio"]) for i in items) / 16000
    print(f"{len(items)} utterances, {len(set(i['speaker'] for i in items))} speakers, {dur / 60:.1f} min audio",
          flush=True)
    rng = np.random.default_rng(1)
    noisy = {"clean": [i["audio"] for i in items],
             "babble5": [add_noise(i["audio"], babble_for(i, items, rng), 5) for i in items],
             "white10": [add_noise(i["audio"], rng.normal(0, 1, len(i["audio"])).astype(np.float32), 10)
                         for i in items]}
    refs = [norm(i["text"]) for i in items]
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, "metrics.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    results["_data"] = {"dataset": "LibriSpeech test-clean (real)", "utterances": len(items),
                        "speakers": len(set(i["speaker"] for i in items)), "audio_minutes": dur / 60}
    for m in a.models:
        model = whisper.load_model(m, device="cpu")
        n_params = sum(p.numel() for p in model.parameters())
        conds = a.slow_models_conditions if m in ("turbo", "large-v3", "medium.en") else a.conditions
        results.setdefault(m, {"params_M": n_params / 1e6})
        for c in conds:
            if c in results[m]:
                continue
            hyps, t0 = [], time.time()
            for x in noisy[c]:
                r = model.transcribe(x, language="en", fp16=False, temperature=0.0,
                                     condition_on_previous_text=False)
                hyps.append(norm(r["text"]))
            el = time.time() - t0
            results[m][c] = {"wer": wer(refs, hyps), "rtf": el / dur, "seconds": el}
            print(f"[{m}] {c}: WER {results[m][c]['wer']:.4f}  RTF {el / dur:.3f}", flush=True)
            json.dump(results, open(res_path, "w"), indent=2)
            if c == "clean":
                with open(os.path.join(a.out, f"samples_{m}.txt"), "w") as f:
                    for it, h in list(zip(items, hyps))[:15]:
                        f.write(f"{it['id']}\n  REF: {norm(it['text'])}\n  HYP: {h}\n")
        if m == a.chunk_model and "clean_3s_chunks" not in results[m]:
            hyps, lat, t0 = [], [], time.time()
            for x in noisy["clean"]:
                parts = []
                for s in range(0, len(x), 48000):
                    ch = x[s:s + 48000]
                    if len(ch) < 8000:
                        continue
                    t1 = time.time()
                    parts.append(model.transcribe(ch, language="en", fp16=False, temperature=0.0,
                                                  condition_on_previous_text=False)["text"])
                    lat.append(time.time() - t1)
                hyps.append(norm(" ".join(parts)))
            results[m]["clean_3s_chunks"] = {"wer": wer(refs, hyps), "rtf": (time.time() - t0) / dur,
                                             "chunk_latency_median_s": float(np.median(lat)),
                                             "chunk_latency_p95_s": float(np.percentile(lat, 95))}
            print(f"[{m}] 3 s chunks: {results[m]['clean_3s_chunks']}", flush=True)
            json.dump(results, open(res_path, "w"), indent=2)
        del model
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
