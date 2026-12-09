# Plan: Real-Time Face Detection and Recognition for Access Control

Project 3 from `Image_Processing_Project_Titles.docx`.
Language: Python. Everything runs inside a virtual env (`.venv`). Nothing is installed globally.

## 1. Reuse strategy (no from-scratch build)

Base project, downloaded to `./upstream/`:
**https://github.com/fmaglia/FaceRecognitionAccessControl**

- ~150 lines, `face_tk_new.py`, Tkinter GUI, webcam, `face_recognition` (dlib) library, access log to text file.
- Matches the objective: live video + recognition + access-time logging.
- Gaps vs. the assignment (the only code we add):
  1. Preprocessing: lighting correction (CLAHE) + noise removal (Gaussian / fastNlMeans). **Required by the objective, missing upstream.**
  2. Access decision: granted / denied banner, unknown-face handling.
  3. Evaluation script on a public dataset (LFW).
  4. Tests + short report.
- Caveat: upstream repo has **no LICENSE file**. Fine for coursework. Credit the author in the README and report. Do not redistribute as own work.
- Fallback if upstream will not run: `nassim-kada/Face-Recognition-System` (Tkinter + admin panel + logs) or `alexandremendoncaalvaro/face-access` (MIT, Arduino lock).

## 2. Environment (all inside venv)

```
cd ~/Workspace/Face-Recognition-System
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install numpy opencv-contrib-python pillow face_recognition pytest scikit-learn
```

Known risks:
- System Python is **3.15.2**. `dlib` (needed by `face_recognition`) may fail to build or have no wheel. Needs `cmake` and `gcc` (both present).
  - Fix 1: `pip install dlib` and let it compile (slow, several minutes).
  - Fix 2: create the venv with an older Python (3.11/3.12) via `uv venv --python 3.12` or `pyenv`.
  - Fix 3: swap `face_recognition` for `opencv` `FaceDetectorYN` + `FaceRecognizerSF` (ONNX models, no dlib). Small code change.
- `tkinter` must exist (`python3 -c "import tkinter"`). On Arch: `sudo pacman -S tk`.
- Wayland (Omarchy): Tkinter and the OpenCV window run through XWayland. Usually fine.
- `face_recognition_models` needs `setuptools` (`pkg_resources`) on new Pythons. Install `setuptools<81` if it errors.

## 3. Media / data files

| Item | Source | Use |
|---|---|---|
| Enrolled faces | 3-5 photos each of the user + 1-2 other people, in `people/<name>.jpg` | Known identities |
| Live video | Webcam `/dev/video0` | Real-time test |
| Recorded test clips | 2 short `.mp4` clips from the webcam (normal light, dim light) | Repeatable, no live camera needed |
| Dim / noisy test images | Made by script: darken + Gaussian noise on the enrolled photos | Prove preprocessing helps |
| LFW subset | Kaggle / scikit-learn `fetch_lfw_people(min_faces_per_person=20)` (auto-download, ~200 MB) | Accuracy numbers |
| Stranger images | A few LFW faces not enrolled | Test "denied" |
| Screenshots | GUI: granted, denied, dim-light before/after | Report |

Privacy: user photos stay local. Add `people/`, `*.mp4`, `logs/` to `.gitignore`.

## 4. Work breakdown

1. **Setup**: venv, install, run upstream unchanged with webcam. Confirm it detects and recognizes.
2. **Preprocessing module** `preprocess.py`:
   - Convert BGR to LAB, apply CLAHE on L channel (lighting correction).
   - `cv2.GaussianBlur` or `cv2.fastNlMeansDenoisingColored` (noise removal).
   - Optional gamma correction for very dark frames.
   - Hook into the frame loop before `face_locations`.
3. **Access control logic**:
   - Distance threshold (default 0.6, tune to ~0.5 for stricter).
   - Granted / denied overlay, green / red box.
   - Cooldown so one person is not logged every frame.
   - Log CSV: `timestamp, name, decision, distance`.
4. **Performance**: downscale frame to 1/4 for detection, process every 2nd frame, HOG model (CPU). Target ≥ 10 FPS.
5. **Evaluation** `evaluate.py`: on the LFW subset, compute accuracy, false accept rate (FAR), false reject rate (FRR), with and without preprocessing. Also on the darkened / noisy set.
6. **Tests** (`pytest`, `tests/`):
   - Preprocess: output shape / dtype equals input; mean brightness of dark image increases.
   - Enrollment: every file in `people/` yields exactly one encoding.
   - Match: enrolled photo recognized as itself; stranger returns Unknown.
   - Log writer: writes a valid CSV row.
7. **Manual tests** (checklist):
   - [ ] Enrolled face, normal light: granted
   - [ ] Enrolled face, dim light: granted (with preprocessing)
   - [ ] Stranger: denied
   - [ ] Photo of the user on a phone screen: **expected to be accepted**. No liveness check. Record as a known limitation.
   - [ ] No face in frame: no crash
   - [ ] Two faces in frame
   - [ ] Camera unplugged / busy: clear error message
   - [ ] Window close releases camera
8. **Finishing**:
   - `README.md`: setup, run, enroll, credits to upstream and `face_recognition`.
   - `requirements.txt` from `pip freeze` of the venv.
   - Short report: pipeline diagram, before / after preprocessing images, metrics table, limitations (no liveness, lighting, pose, dataset bias).
   - Clean repo: `.gitignore`, remove stray files.

## 5. Final layout

```
Face-Recognition-System/
  PLAN.md
  README.md
  requirements.txt
  .gitignore
  .venv/                 (not committed)
  upstream/              (cloned base project, untouched reference)
  app/
    main.py              (upstream GUI + our hooks)
    preprocess.py
    access.py
    evaluate.py
  people/                (enrolled faces, private)
  samples/               (test clips, generated dark / noisy images)
  logs/access_log.csv
  tests/
  report/                (screenshots, metrics, report.md)
```

## 6. Done criteria

- Runs from a fresh venv with `pip install -r requirements.txt` then `python app/main.py`.
- Live webcam shows boxes and names; known = granted, unknown = denied; each event is logged.
- Preprocessing demonstrably improves dim / noisy recognition (numbers in report).
- `pytest` passes.
- Limitations documented.

## 7. Open questions for the user

- Does the camera at `/dev/video0` give a real image (not IR-only)? Checked at step 1.
- Are 3-5 photos of you OK to enroll locally?
- Is a report document required, or only working code + README?
