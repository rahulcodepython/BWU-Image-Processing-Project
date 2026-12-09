#!/usr/bin/env python3
"""Preflight check, auto-setup and launcher for the face access-control project.

Uses only the standard library, so it runs with the plain system Python.
Everything is installed inside ./.venv; nothing is installed globally.

Usage:
    python3 scripts/setup_check.py               # check, fix, then run the app
    python3 scripts/setup_check.py --check-only  # check and fix, do not run
    python3 scripts/setup_check.py --install-system  # also try sudo package install
"""
import argparse
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
UPSTREAM = ROOT / "upstream"
UPSTREAM_URL = "https://github.com/fmaglia/FaceRecognitionAccessControl"
MODELS_URL = "git+https://github.com/ageitgey/face_recognition_models"
APP = UPSTREAM / "face_tk_new.py"
PEOPLE = UPSTREAM / "people"
LOGS = UPSTREAM / "logs"
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
PIP_PACKAGES = ["numpy", "opencv-contrib-python", "pillow", "face_recognition", "setuptools<81"]
MODEL_FILES = [
    "dlib_face_recognition_resnet_model_v1.dat",
    "shape_predictor_68_face_landmarks.dat",
    "shape_predictor_5_face_landmarks.dat",
    "mmod_human_face_detector.dat",
]

problems = []  # (message) of things that could not be fixed


def say(tag, msg):
    print(f"[{tag:>4}] {msg}", flush=True)


def run(cmd, **kw):
    return subprocess.run(cmd, text=True, capture_output=True, **kw)


def vpython():
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def venv_run(code):
    """Run a Python snippet in the venv; return (ok, output)."""
    r = run([str(vpython()), "-W", "ignore", "-c", code])
    return r.returncode == 0, (r.stdout + r.stderr).strip()


# ---------------------------------------------------------------- checks
def check_python():
    v = sys.version_info
    if v < (3, 8):
        problems.append(f"Python {v.major}.{v.minor} is too old, need 3.8 or newer.")
        say("FAIL", f"Python {v.major}.{v.minor}")
    else:
        say("OK", f"Python {v.major}.{v.minor}.{v.micro}")


def check_system_tools(install_system):
    missing = []
    for tool in ("git", "cmake", "gcc"):
        if shutil.which(tool):
            say("OK", f"{tool} found")
        else:
            say("MISS", f"{tool} not found")
            missing.append(tool)
    r = run([sys.executable, "-c", "import tkinter"])
    if r.returncode == 0:
        say("OK", "tkinter available")
    else:
        say("MISS", "tkinter not available")
        missing.append("tk")
    if not missing:
        return
    pkg = {"git": "git", "cmake": "cmake", "gcc": "gcc", "tk": "tk"}
    names = " ".join(pkg[m] for m in missing)
    if shutil.which("pacman"):
        cmd = f"sudo pacman -S --needed {names}"
    elif shutil.which("apt-get"):
        names = names.replace("gcc", "build-essential").replace("tk", "python3-tk")
        cmd = f"sudo apt-get install -y {names}"
    elif shutil.which("dnf"):
        names = names.replace("tk", "python3-tkinter")
        cmd = f"sudo dnf install -y {names}"
    else:
        cmd = None
    if cmd and install_system:
        say("FIX", f"running: {cmd}")
        if subprocess.call(cmd, shell=True) != 0:
            problems.append(f"System install failed. Run manually: {cmd}")
    elif cmd:
        problems.append(f"Missing system packages ({', '.join(missing)}). Run: {cmd}  (or rerun with --install-system)")
    else:
        problems.append(f"Missing system packages: {', '.join(missing)}. Install them with your package manager.")


def ensure_venv():
    if vpython().exists():
        say("OK", f"venv present at {VENV}")
        return
    say("FIX", "creating virtual environment")
    venv.EnvBuilder(with_pip=True).create(VENV)
    if not vpython().exists():
        problems.append("Could not create the virtual environment.")


def ensure_packages():
    if not vpython().exists():
        return
    ok, _ = venv_run("import numpy, cv2, PIL, dlib, face_recognition")
    ok_st, _ = venv_run("import pkg_resources")
    if ok and ok_st:
        say("OK", "python packages import correctly")
        return
    say("FIX", "installing python packages into the venv (dlib may compile, this can take minutes)")
    run([str(vpython()), "-m", "pip", "install", "--upgrade", "pip", "wheel"])
    r = run([str(vpython()), "-m", "pip", "install", *PIP_PACKAGES])
    if r.returncode != 0:
        problems.append("pip install failed:\n" + "\n".join(r.stderr.strip().splitlines()[-8:]))
        say("FAIL", "pip install failed")
        return
    # face_recognition needs the pretrained models, installed from git
    ok_m, _ = venv_run("import face_recognition_models")
    if not ok_m:
        say("FIX", "installing face_recognition_models from git")
        r = run([str(vpython()), "-m", "pip", "install", MODELS_URL])
        if r.returncode != 0:
            problems.append("face_recognition_models install failed:\n" + "\n".join(r.stderr.strip().splitlines()[-8:]))
    ok, out = venv_run("import numpy, cv2, PIL, dlib, face_recognition")
    if ok:
        say("OK", "python packages installed and import correctly")
    else:
        problems.append("Packages still fail to import:\n" + "\n".join(out.splitlines()[-6:]))
        say("FAIL", "import check failed")


def check_models():
    if not vpython().exists():
        return
    ok, out = venv_run(
        "import face_recognition_models as m, os;"
        "from pathlib import Path;"
        "d=Path(m.__file__).parent/'models';print(d);"
        "print(' '.join(p.name for p in d.glob('*.dat')))"
    )
    if not ok:
        problems.append("Cannot locate face_recognition_models.")
        return
    lines = out.splitlines()
    found = set(lines[-1].split()) if lines else set()
    miss = [f for f in MODEL_FILES if f not in found]
    if miss:
        problems.append("Model files missing: " + ", ".join(miss))
        say("FAIL", "model files missing")
    else:
        say("OK", f"{len(MODEL_FILES)} dlib model files present")


def ensure_upstream():
    if APP.exists():
        say("OK", "upstream application present")
        return
    if not shutil.which("git"):
        problems.append("git is needed to download the upstream project.")
        return
    say("FIX", f"cloning {UPSTREAM_URL}")
    r = run(["git", "clone", "--depth", "1", UPSTREAM_URL, str(UPSTREAM)])
    if r.returncode != 0 or not APP.exists():
        problems.append("Could not clone upstream project:\n" + r.stderr.strip())


def ensure_dirs():
    for d in (PEOPLE, LOGS):
        if not d.exists():
            say("FIX", f"creating {d.relative_to(ROOT)}")
            d.mkdir(parents=True, exist_ok=True)
        else:
            say("OK", f"{d.relative_to(ROOT)} present")


def check_enrolment():
    """The upstream app crashes on non-image files or images without a face."""
    if not vpython().exists() or not PEOPLE.exists():
        return
    files = [p for p in PEOPLE.iterdir() if p.is_file()]
    bad_type = [p.name for p in files if p.suffix.lower() not in IMG_EXT]
    imgs = [p for p in files if p.suffix.lower() in IMG_EXT]
    if bad_type:
        problems.append(
            "Non-image files in upstream/people/ crash the app: "
            + ", ".join(bad_type) + ". Move or delete them."
        )
    if not imgs:
        problems.append("No enrolment images in upstream/people/. Add at least one photo (name = identity).")
        return
    code = (
        "import sys, face_recognition as fr;"
        "[print(p, len(fr.face_encodings(fr.load_image_file(p)))) for p in sys.argv[1:]]"
    )
    r = run([str(vpython()), "-W", "ignore", "-c", code, *map(str, imgs)])
    for line in r.stdout.splitlines():
        path, n = line.rsplit(" ", 1)
        name = Path(path).name
        if int(n) == 0:
            problems.append(f"No face found in enrolment image {name}.")
            say("FAIL", f"{name}: no face found")
        else:
            say("OK", f"{name}: {n} face(s) found")


def check_camera():
    if not vpython().exists():
        return
    code = (
        "import cv2,time;c=cv2.VideoCapture(0)\n"
        "if not c.isOpened(): print('NOCAM')\n"
        "else:\n"
        " f=None\n"
        " for _ in range(60): ok,f=c.read(); time.sleep(.03)\n"
        " print('DARK' if f is None or f.mean()<20 else 'OK')\n"
    )
    ok, out = venv_run(code)
    state = out.splitlines()[-1] if out else "NOCAM"
    if state == "OK":
        say("OK", "webcam gives a lit image")
    elif state == "DARK":
        say("WARN", "webcam opens but image is black or very dark (cover on lens? dark room?)")
    else:
        say("WARN", "no webcam at index 0 (the app will fail to read frames)")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-only", action="store_true", help="check and fix, but do not launch the app")
    ap.add_argument("--install-system", action="store_true", help="try sudo to install missing system packages")
    args = ap.parse_args()

    print(f"Project root: {ROOT}\n")
    check_python()
    check_system_tools(args.install_system)
    ensure_venv()
    ensure_packages()
    check_models()
    ensure_upstream()
    ensure_dirs()
    check_enrolment()
    check_camera()

    print()
    if problems:
        print("Cannot start. Fix these first:")
        for i, p in enumerate(problems, 1):
            print(f" {i}. {p}")
        return 1
    print("All checks passed.")
    if args.check_only:
        return 0
    print("Starting application...\n")
    os.chdir(UPSTREAM)  # the app uses relative paths: people/ and logs/
    return subprocess.call([str(vpython()), APP.name])


if __name__ == "__main__":
    sys.exit(main())
