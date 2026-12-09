#!/usr/bin/env python3
"""Reproducible experiments for the paper. Run inside the venv:
    .venv/bin/python scripts/experiments.py [--lfw-cache DIR]
Writes docs/results/results.json.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import cv2
import face_recognition as fr
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results"
OUT.mkdir(parents=True, exist_ok=True)
PROFILE = ROOT / "upstream" / "people" / "Profile.png"


# ------------------------------------------------------------ preprocessing
def clahe(bgr, clip=3.0):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(bgr):
    return cv2.fastNlMeansDenoisingColored(bgr, None, 7, 7, 7, 21)


def both(bgr):
    return denoise(clahe(bgr))


COND = {"raw": lambda x: x, "clahe": clahe, "denoise": denoise, "both": both}


def encode(bgr, upsample=1):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    locs = fr.face_locations(rgb, number_of_times_to_upsample=upsample)
    if not locs:
        return None
    e = fr.face_encodings(rgb, locs[:1])
    return e[0] if e else None


def degrade(bgr, brightness, sigma, rng):
    x = bgr.astype(np.float32) * brightness
    if sigma:
        x = x + rng.normal(0, sigma, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


# ------------------------------------------------------------ experiment A
def exp_sweep(seeds=5):
    bgr = cv2.resize(cv2.imread(str(PROFILE)), (0, 0), fx=0.5, fy=0.5)
    ref = encode(bgr)
    brightness = [1.0, 0.5, 0.3, 0.15, 0.08]
    sigmas = [0, 10, 25, 40]
    rows = []
    for b in brightness:
        for s in sigmas:
            for name, fn in COND.items():
                d, det = [], 0
                for seed in range(seeds if s else 1):
                    x = degrade(bgr, b, s, np.random.default_rng(seed))
                    e = encode(fn(x))
                    if e is not None:
                        det += 1
                        d.append(float(np.linalg.norm(e - ref)))
                n = seeds if s else 1
                rows.append({"brightness": b, "sigma": s, "cond": name, "detected": det, "trials": n,
                             "mean_dist": float(np.mean(d)) if d else None,
                             "std_dist": float(np.std(d)) if d else None})
        print("sweep brightness", b, flush=True)
    return rows


# ------------------------------------------------------------ experiment B
def exp_lfw(cache, n_enrol=30, probes_per=10):
    from sklearn.datasets import fetch_lfw_people
    d = fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.0, data_home=cache)
    imgs = (d.images * 255).astype(np.uint8)  # RGB order
    imgs = np.ascontiguousarray(imgs[..., ::-1])  # to BGR for OpenCV
    rng = np.random.default_rng(0)
    ids = rng.permutation(len(d.target_names))
    enrol_ids, stranger_ids = ids[:n_enrol], ids[n_enrol:n_enrol + 20]

    def prep(x):
        return cv2.resize(x, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    def enc(x, fn):
        e = encode(fn(prep(x)), upsample=1)
        if e is None:  # fall back to whole image as the face box
            y = fn(prep(x))
            rgb = cv2.cvtColor(y, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            e = fr.face_encodings(rgb, [(0, w, h, 0)])[0]
            return e, False
        return e, True

    result = {}
    for cname in ("raw", "both"):
        fn = COND[cname]
        gallery, gnames, genuine, impostor, found, total = [], [], [], [], 0, 0
        for pid in enrol_ids:
            idx = np.where(d.target == pid)[0]
            e, f = enc(imgs[idx[0]], fn)
            gallery.append(e); gnames.append(int(pid)); found += f; total += 1
        gallery = np.array(gallery)
        for pid in enrol_ids:
            idx = np.where(d.target == pid)[0][1:1 + probes_per]
            for i in idx:
                e, f = enc(imgs[i], fn); found += f; total += 1
                genuine.append((int(pid), e))
        for pid in stranger_ids:
            idx = np.where(d.target == pid)[0][:probes_per // 2]
            for i in idx:
                e, f = enc(imgs[i], fn); found += f; total += 1
                impostor.append(e)
        def best(e):
            dist = np.linalg.norm(gallery - e, axis=1)
            k = int(np.argmin(dist)); return gnames[k], float(dist[k])
        g = [(pid,) + best(e) for pid, e in genuine]
        im = [best(e)[1] for e in impostor]
        curve = []
        for tau in np.round(np.arange(0.30, 0.801, 0.05), 2):
            frr = float(np.mean([not (n == pid and dd <= tau) for pid, n, dd in g]))
            far = float(np.mean([dd <= tau for dd in im]))
            curve.append({"tau": float(tau), "FRR": frr, "FAR": far})
        result[cname] = {"detector_hit_rate": found / total, "n_gallery": len(gallery),
                         "n_genuine": len(g), "n_impostor": len(im),
                         "genuine_mean_dist": float(np.mean([x[2] for x in g])),
                         "impostor_mean_dist": float(np.mean(im)), "curve": curve}
        print("lfw", cname, "done", flush=True)
    return result


# ------------------------------------------------------------ experiment C
def exp_timing(reps=20):
    bgr = cv2.imread(str(PROFILE))
    h, w = bgr.shape[:2]
    side = min(h, w)
    crop = bgr[:side, :side]
    frame = cv2.resize(crop, (640, 480))
    small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    out = {}
    def timeit(fn):
        t = []
        for _ in range(reps):
            s = time.perf_counter(); fn(); t.append((time.perf_counter() - s) * 1000)
        return float(np.mean(t)), float(np.std(t))
    out["clahe_ms"] = timeit(lambda: clahe(small))
    out["denoise_ms"] = timeit(lambda: denoise(small))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    out["detect_ms"] = timeit(lambda: fr.face_locations(rgb))
    locs = fr.face_locations(rgb)
    out["faces_in_frame"] = len(locs)
    out["encode_ms"] = timeit(lambda: fr.face_encodings(rgb, locs))
    total_raw = out["detect_ms"][0] + out["encode_ms"][0]
    total_pre = total_raw + out["clahe_ms"][0] + out["denoise_ms"][0]
    out["fps_raw"] = 1000 / total_raw
    out["fps_with_preprocessing"] = 1000 / total_pre
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lfw-cache", default=str(ROOT / ".lfw_cache"))
    a = ap.parse_args()
    res = {"timing": exp_timing()}
    print("timing done", flush=True)
    res["sweep"] = exp_sweep()
    res["lfw"] = exp_lfw(a.lfw_cache)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "results.json")
