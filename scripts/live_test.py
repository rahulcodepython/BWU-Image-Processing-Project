#!/usr/bin/env python3
"""Live webcam test against the enrolled photo. Run in the venv:
    .venv/bin/python scripts/live_test.py [seconds]
Look at the camera. Writes docs/results/live.json.
"""
import json, sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import cv2, numpy as np, face_recognition as fr

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "results"; OUT.mkdir(parents=True, exist_ok=True)
secs = float(sys.argv[1]) if len(sys.argv) > 1 else 25
tau = 0.6
ref = fr.face_encodings(fr.load_image_file(str(ROOT / "upstream/people/Profile.png")))[0]
cap = cv2.VideoCapture(0)
for _ in range(60): cap.read(); time.sleep(.03)   # auto-exposure warm-up
frames = detected = granted = 0
dists, times = [], []
best = (9, None)
t0 = time.time()
while time.time() - t0 < secs:
    ok, f = cap.read()
    if not ok: continue
    s = time.perf_counter()
    small = cv2.resize(f, (0, 0), fx=.5, fy=.5)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    locs = fr.face_locations(rgb)
    encs = fr.face_encodings(rgb, locs)
    times.append((time.perf_counter() - s) * 1000)
    frames += 1
    if encs:
        detected += 1
        d = float(fr.face_distance([ref], encs[0])[0]); dists.append(d)
        ok_ = d <= tau; granted += ok_
        if d < best[0]:
            g = f.copy()
            for (t, r, b, l) in locs:
                cv2.rectangle(g, (l*2, t*2), (r*2, b*2), (0, 200, 0) if ok_ else (0, 0, 255), 2)
                cv2.putText(g, f"{'GRANTED' if ok_ else 'DENIED'} d={d:.3f}", (l*2, max(15, t*2-8)), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
            best = (d, g)
cap.release()
res = {"seconds": secs, "frames": frames, "frames_with_face": detected, "granted_frames": int(granted),
       "distance_min": min(dists) if dists else None, "distance_mean": float(np.mean(dists)) if dists else None,
       "distance_max": max(dists) if dists else None,
       "mean_ms_per_frame": float(np.mean(times)) if times else None,
       "fps": 1000 / float(np.mean(times)) if times else None}
(OUT / "live.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
