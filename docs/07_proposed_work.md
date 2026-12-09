# 4. Proposed Work

## 4.1 Design principle

The goal is a complete, working access-control system with the least new code. The recognition model is not trained here. The base is the public repository FaceRecognitionAccessControl by fmaglia (https://github.com/fmaglia/FaceRecognitionAccessControl), a Tkinter application of about 150 lines that loads enrolment photos from a `people/` folder, recognises faces from the webcam and appends an access time to a text log. The repository has no license file, so it is used here for coursework with credit to its author and is not redistributed as original work. New code is limited to the parts the base lacks.

## 4.2 System architecture

The system is a linear pipeline with a feedback and logging stage at the end:

```
Webcam -> Frame capture -> [Preprocessing] -> Face detection -> Face encoding
       -> Nearest-identity search -> Threshold decision -> Overlay + Access log
```

An enrolment phase runs once at startup and builds the gallery that the nearest-identity search uses.

## 4.3 Startup and environment check

Before the application starts, `scripts/setup_check.py` verifies and, where possible, repairs the environment. It uses only the Python standard library so it can run on a machine with nothing installed. It checks the Python version; the system tools git, cmake, gcc and Tkinter; the virtual environment; the Python packages and whether they import; the four pretrained dlib model files; the upstream repository; the `people/` and `logs/` folders; the enrolment images; and the webcam. Missing Python packages are installed inside `.venv`, the upstream repository is cloned if absent and missing folders are created. System packages need administrator rights, so the script prints the exact command and runs it only when the user passes `--install-system`. It stops with a numbered list of problems if any remain, and otherwise launches the application. It also encodes the one compatibility fix found during setup: `face_recognition_models` imports `pkg_resources`, which is missing from recent versions of setuptools, so setuptools is pinned below version 81.

## 4.4 Enrolment

Each image in `people/` is loaded and passed to the encoder once, and the resulting 128-dimensional vector is stored with the file name as identity. An image must contain a detectable face; the base application crashes on a non-image file or an image with no face, and the startup script reports these cases before launch. More than one photo per person improves robustness, because the gallery can then hold several vectors per identity.

## 4.5 Frame processing

Each frame is resized to half its width and height. The base application resizes to reduce the cost of detection, and the measurements in Section 5.4 show that the encoder and detector dominate the time budget. The frame is then optionally preprocessed (Section 4.6), converted to RGB and passed to the HOG detector. Each returned face is encoded, and the nearest enrolled identity is found by Euclidean distance (Section 3.2). Box coordinates are scaled back to full resolution for display.

## 4.6 Preprocessing stage

The objective of the project calls for lighting correction and noise removal, so a preprocessing module implements two operators from Section 3.5: CLAHE applied to the LAB lightness channel, and non-local means denoising. The module is optional and switchable per operator. The measurements in Section 5 show that neither operator helps in every condition, so the module is designed to be applied *conditionally*:

- Estimate frame brightness as the mean of the lightness channel.
- Estimate noise, for example from the median absolute deviation of a high-pass filtered copy of the frame.
- Apply CLAHE only when the frame is dark and the noise estimate is low.
- Apply denoising only when the noise estimate is high and the frame is not dark.
- Apply neither otherwise.

This gating follows the trends in Section 5.2. It is a design derived from those measurements and it has not itself been evaluated.

## 4.7 Decision and logging

For each face the nearest enrolled identity and its distance are computed. If the distance is at most $\tau$, access is granted: a green box and the person's name are drawn, and an event is logged. Otherwise the face is labelled *Unknown* with a red box and the event is logged as denied. The base application only labels recognised faces. A face with no match receives no label, so the base has no denied state. A cooldown of a few seconds per identity prevents the same person being logged on every frame. The log is a tab-separated or CSV text file, one file per day, with the time, identity, decision and distance.

## 4.8 Algorithm

```
Algorithm 1: Real-time access control
Input : webcam stream, enrolment folder P, threshold tau, cooldown T_c
Output: access decisions and log

 1  G <- {}
 2  for each image x in P:
 3      e <- encode(x);  if no face: report and skip
 4      G <- G U {(name(x), e)}
 5  last_seen <- {}
 6  while camera open:
 7      I <- read frame;  S <- resize(I, 0.5)
 8      if dark(S) and low_noise(S):  S <- CLAHE(S)
 9      elif noisy(S) and not dark(S): S <- NLM(S)
10      for each face box b in detect(S):
11          e <- encode(S, b)
12          (k*, d) <- nearest(G, e)
13          if d <= tau:  label <- name(k*), colour <- green
14          else:         label <- "Unknown", colour <- red
15          draw(I, scale(b), label, colour)
16          if now - last_seen[label] > T_c:
17              log(time, label, grant/deny, d);  last_seen[label] <- now
18      show(I)
```

## 4.9 Fixes to the base application

Inspection of the base code found three defects. First, an unknown face receives no label, because nothing is appended to the list of names when no enrolled face matches. Second, the program crashes at start-up if the `logs/` folder is missing. Third, it crashes if `people/` holds a non-image file or an image without a detectable face. The startup script creates the folder and reports the third case; the first is addressed by the decision rule in Section 4.7.

## 4.10 Known limitation: presentation attacks

The system performs no liveness detection. A photograph or video of an enrolled person shown to the camera is expected to be accepted, because the encoder compares appearance only. Defences include blink or head-movement challenges, texture analysis, depth sensing and infrared imaging. None is implemented here, and the system should not be used to protect anything of value without one.
