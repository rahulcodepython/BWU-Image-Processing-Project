#!/usr/bin/env python3
"""Face Access Control: the only entry point.   Run:  python3 main.py

1. Configure : creates .venv, installs missing packages, checks tools.
2. Load      : reads every photo in people/ (file name = person name).
3. Scan      : opens a Tkinter window with the live camera.
4. Capture   : press Capture -> the frame is processed -> the name is shown.
5. Next      : press Next -> back to the live camera for the next person.
"""
import csv
import os
import shutil
import subprocess
import sys
import venv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PEOPLE = ROOT / "people"
LOGS = ROOT / "logs"
THRESHOLD = 0.55          # max face distance to accept (0.6 = library default, looser)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

PIP_PACKAGES = ["setuptools<81", "numpy", "Pillow", "opencv-python", "dlib", "face_recognition"]
MODELS_GIT = "git+https://github.com/ageitgey/face_recognition_models"


# ----------------------------------------------------------------- 1. configure
def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def can_import(py: Path, code: str) -> bool:
    return subprocess.run([str(py), "-c", code], capture_output=True).returncode == 0


def bootstrap():
    """Make sure .venv has everything, then re-run this file inside it."""
    if Path(sys.prefix).resolve() == VENV.resolve():
        return
    print("[setup] checking system tools")
    missing = [t for t in ("cmake", "gcc", "git") if not shutil.which(t)]
    if missing:
        sys.exit(f"Missing system tools: {', '.join(missing)}.\n"
                 "Arch: sudo pacman -S cmake gcc git tk    Debian/Ubuntu: sudo apt install cmake build-essential git python3-tk")
    if not VENV.exists():
        print("[setup] creating .venv")
        venv.create(VENV, with_pip=True)
    py = venv_python()
    if not can_import(py, "import tkinter"):
        sys.exit("Tkinter missing. Arch: sudo pacman -S tk    Debian/Ubuntu: sudo apt install python3-tk")
    if not can_import(py, "import cv2, numpy, PIL, dlib, face_recognition"):
        print("[setup] installing packages (dlib build can take several minutes)")
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", *PIP_PACKAGES])
    if not can_import(py, "import face_recognition_models"):
        print("[setup] installing face models")
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", MODELS_GIT])
    PEOPLE.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    print("[setup] ready, starting")
    os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])


# ----------------------------------------------------------------- 2. load
def load_gallery(fr):
    """Return (names, encodings, warnings) from the photos in people/."""
    names, encs, warns = [], [], []
    for f in sorted(PEOPLE.iterdir()):
        if f.suffix.lower() not in IMAGE_EXT:
            continue
        found = fr.face_encodings(fr.load_image_file(str(f)))
        if len(found) != 1:
            warns.append(f"{f.name}: {len(found)} faces found, skipped")
            continue
        names.append(f.stem)
        encs.append(found[0])
    return names, encs, warns


def log_event(name, decision, dist):
    LOGS.mkdir(exist_ok=True)
    path = LOGS / f"{datetime.now():%Y-%m-%d}.csv"
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "name", "decision", "distance"])
        w.writerow([datetime.now().strftime("%H:%M:%S"), name, decision, "" if dist is None else f"{dist:.3f}"])


# ----------------------------------------------------------------- 3-5. GUI
def run_app():
    import tkinter as tk
    import cv2
    import numpy as np
    import face_recognition as fr
    from PIL import Image, ImageTk

    PEOPLE.mkdir(exist_ok=True)
    names, encs, warns = load_gallery(fr)

    root = tk.Tk()
    root.title("Face Access Control")
    root.resizable(False, False)
    view = tk.Label(root)
    view.pack(padx=8, pady=8)
    status = tk.Label(root, font=("Helvetica", 16, "bold"), pady=6)
    status.pack()
    info = tk.Label(root, font=("Helvetica", 10), fg="#555")
    info.pack()
    btn = tk.Button(root, text="Capture", font=("Helvetica", 14), width=14, pady=6)
    btn.pack(pady=8)

    info.config(text=f"{len(names)} enrolled: {', '.join(names) or 'none'}" + (f"   |   {warns[0]}" if warns else ""))
    if not names:
        status.config(text=f"No photos in {PEOPLE.name}/ : add one photo per person", fg="#b45309")

    cam = cv2.VideoCapture(0)
    state = {"mode": "live", "last": None}

    def show(frame_bgr):
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        photo = ImageTk.PhotoImage(img)
        view.configure(image=photo)
        view.image = photo

    def tick():
        if state["mode"] == "live":
            ok, frame = cam.read()
            if ok:
                state["last"] = frame
                show(frame)
            elif not cam.isOpened():
                status.config(text="Camera not available", fg="#b91c1c")
        root.after(30, tick)

    def process(frame):
        small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locs = fr.face_locations(rgb)
        found = fr.face_encodings(rgb, locs)
        out, results = frame.copy(), []
        for (t, r, b, l), e in zip(locs, found):
            name, dist = "Unknown", None
            if encs:
                d = fr.face_distance(encs, e)
                k = int(np.argmin(d))
                dist = float(d[k])
                if dist <= THRESHOLD:
                    name = names[k]
            ok = name != "Unknown"
            color = (60, 180, 60) if ok else (50, 50, 220)
            t, r, b, l = t * 2, r * 2, b * 2, l * 2
            cv2.rectangle(out, (l, t), (r, b), color, 2)
            cv2.putText(out, name, (l, max(18, t - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            log_event(name, "GRANT" if ok else "DENY", dist)
            results.append(name)
        return out, results

    def on_button():
        if state["mode"] == "live":
            if state["last"] is None:
                status.config(text="No camera image yet", fg="#b91c1c")
                return
            status.config(text="Processing...", fg="#333")
            root.update_idletasks()
            out, results = process(state["last"])
            show(out)
            state["mode"] = "result"
            btn.config(text="Next")
            if not results:
                status.config(text="No face found", fg="#b45309")
            else:
                shown = ", ".join(results)
                bad = all(n == "Unknown" for n in results)
                status.config(text=("Unknown person" if len(results) == 1 and bad else shown),
                              fg="#b91c1c" if bad else "#15803d")
        else:
            state["mode"] = "live"
            status.config(text="", fg="#333")
            btn.config(text="Capture")

    btn.config(command=on_button)

    def close():
        cam.release()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    tick()
    root.mainloop()


if __name__ == "__main__":
    bootstrap()
    run_app()
