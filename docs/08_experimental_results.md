# 5. Experimental Results

All numbers in this section were produced by `scripts/experiments.py` and are stored in `docs/results/results.json`. The script is deterministic: random generators are seeded. No numbers are taken from the literature.

## 5.1 Setup

- Machine: Linux, 16 logical CPU cores, no GPU. Python 3.15.2 in a virtual environment.
- Libraries: dlib 20.0.1, face_recognition 1.3.0, opencv-contrib-python 5.1.0.95, NumPy 2.5.5, scikit-learn.
- Detector: dlib HOG. Encoder: dlib ResNet-style model, 128 dimensions. Default threshold 0.6.
- Enhancement: CLAHE with clip limit 3.0 and an $8 \times 8$ grid; `fastNlMeansDenoisingColored` with $h = 7$, patch 7, search window 21.

## 5.2 Experiment A: brightness and noise degradation of one identity

**Protocol.** The enrolment photograph `Profile.png` (halved in size) is the gallery entry. Degraded copies are made by multiplying intensities by a brightness factor $\beta \in \{1.0, 0.5, 0.3, 0.15, 0.08\}$ and adding zero-mean Gaussian noise of standard deviation $\sigma \in \{0, 10, 25, 40\}$ grey levels. Each degraded image is processed by four conditions (raw, CLAHE, NLM, CLAHE then NLM), detected and encoded. Cells with noise use 5 random seeds; noise-free cells are deterministic and use 1. The table reports the mean distance to the enrolled embedding, with "n/d" when the detector found no face in any trial. The value in brackets is the number of trials in which a face was detected.

**Important caveat.** The degraded images are copies of the *same photograph* as the enrolment, not independent captures. The raw clean distance is therefore exactly 0.000, and the numbers measure sensitivity to degradation, not identification accuracy on new images. A distance above 0.6 would be a false reject.

| $\beta$ | $\sigma$ | Raw | CLAHE | NLM | CLAHE + NLM |
|---|---|---|---|---|---|
| 1.0 | 0 | 0.000 | 0.214 | 0.139 | 0.223 |
| 1.0 | 10 | 0.117 | 0.228 | 0.143 | 0.210 |
| 1.0 | 25 | 0.259 | 0.287 | **0.199** | 0.304 |
| 1.0 | 40 | 0.325 | 0.340 | 0.329 | 0.347 |
| 0.5 | 0 | 0.112 | 0.138 | 0.192 | 0.191 |
| 0.5 | 10 | 0.217 | 0.256 | 0.192 | 0.237 |
| 0.5 | 25 | 0.346 | 0.381 | 0.343 | 0.368 |
| 0.5 | 40 | 0.413 (4/5) | 0.583 (5/5) | 0.408 (4/5) | 0.575 (5/5) |
| 0.3 | 0 | 0.162 | **0.109** | 0.230 | 0.181 |
| 0.3 | 10 | 0.276 | 0.324 | 0.240 | 0.339 |
| 0.3 | 25 | 0.404 (4/5) | 0.648 (5/5) | 0.409 (4/5) | 0.651 (5/5) |
| 0.3 | 40 | n/d | n/d | n/d | n/d |
| 0.15 | 0 | 0.216 | **0.149** | 0.295 | 0.192 |
| 0.15 | 10 | 0.402 | 0.432 | 0.387 | 0.508 |
| 0.15 | 25 | n/d | n/d | n/d | n/d |
| 0.15 | 40 | n/d | n/d | n/d | n/d |
| 0.08 | 0 | 0.288 | **0.271** | 0.389 | 0.340 |
| 0.08 | 10 to 40 | n/d | n/d | n/d | n/d |

**Findings.**

1. *CLAHE helps in dark, clean frames.* With $\sigma = 0$ and $\beta \le 0.3$, CLAHE lowers the distance (0.162 to 0.109, 0.216 to 0.149, 0.288 to 0.271). It does not help once noise is present: at $\sigma = 10$ it raises the distance at every brightness, because it amplifies noise together with signal.
2. *NLM helps when noise is present, and hurts when it is not.* At $\beta = 1.0$ and $\sigma = 25$ it lowers the distance from 0.259 to 0.199, and at $\sigma = 10$ it lowers it for $\beta \le 0.5$ (for example 0.276 to 0.240 at $\beta = 0.3$). At $\beta = 1.0$ and $\sigma = 10$ it slightly hurts (0.117 to 0.143), and on noise-free images it always raises the distance. At $\sigma = 40$ it gives no useful gain.
3. *The combination rarely helps.* CLAHE followed by NLM was no better than raw in most cells and clearly worse in several.
4. *Enhancement can rescue detection, but not always recognition.* In two cells (brightness 0.3 with $\sigma = 25$, and brightness 0.5 with $\sigma = 40$) CLAHE detected the face in 5 of 5 trials where the raw image gave 4 of 5. However the resulting distance (0.648 in the first case) exceeds 0.6, so a detected face would still be rejected.
5. *There is a hard floor.* When the frame is very dark or very noisy ($\beta = 0.3$ with $\sigma = 40$; $\beta = 0.15$ with $\sigma \ge 25$; $\beta = 0.08$ with $\sigma \ge 10$) no condition recovers the face. Enhancement cannot restore information that is not in the frame.
6. *Applying any operator to a clean image changes the embedding.* At $\beta = 1.0$ and $\sigma = 0$, CLAHE alone moves the distance from 0 to 0.214 and NLM to 0.139, because the encoder sees a different image from the enrolment. This is a cost of enhancing frames that did not need it, and it motivates the conditional design in Section 4.6.

## 5.3 Experiment B: open-set identification on LFW

**Protocol.** From the 62 LFW people with at least 20 images, 30 were chosen at random (seed 0) as enrolled identities and 20 others as strangers. One image per enrolled person forms the gallery. Probes are 10 further images of each enrolled person (300 genuine probes) and 5 images of each stranger (100 impostor probes). The $125 \times 94$ crops are upsampled by 2 before detection. If the HOG detector finds no face, the whole crop is used as the face box, since the LFW crops are already tight. The *detector hit rate* is the fraction of images where HOG succeeded; the remainder used the fallback. Two conditions were run: raw, and CLAHE followed by NLM.

**Results at selected thresholds** (FRR as defined in Section 3.3):

| $\tau$ | Raw FRR | Raw FAR | Pre-processed FRR | Pre-processed FAR |
|---|---|---|---|---|
| 0.45 | 49.0% | 0.0% | 68.0% | 0.0% |
| 0.50 | 26.3% | 0.0% | 46.0% | 1.0% |
| 0.55 | 10.3% | 3.0% | 23.7% | 7.0% |
| 0.60 (default) | 3.0% | 18.0% | 12.3% | 33.0% |
| 0.65 | 1.3% | 47.0% | 8.0% | 69.0% |
| 0.70 | 1.3% | 83.0% | 7.7% | 96.0% |

| Quantity | Raw | CLAHE + NLM |
|---|---|---|
| Detector hit rate | 90.9% | 81.6% |
| Mean distance, genuine probes | 0.448 | 0.486 |
| Mean distance, impostor probes | 0.649 | 0.622 |
| Approximate EER (linear interpolation of the 0.05 grid) | about 5.4% near $\tau = 0.57$ | about 18.6% near $\tau = 0.56$ |

**Findings.**

1. *The default threshold is permissive for access control.* At $\tau = 0.6$ the false accept rate is 18% on this small, low-resolution test, which is too high for a door. Lowering $\tau$ to 0.55 reduces it to 3% at the cost of rejecting about one authorised probe in ten. Choosing $\tau$ is a policy decision: a site that fears intruders accepts more false rejects.
2. *Raw frames outperform pre-processed frames at every threshold.* Preprocessing worsens the separation between genuine and impostor distances (the gap between the two means falls from 0.201 to 0.136) and lowers the detector hit rate. Of the conditions tested, it is harmful on this data.
3. *The genuine and impostor distributions overlap.* Mean genuine distance 0.448 against mean impostor distance 0.649 shows that the model separates identities, but the overlap explains why the error rates change quickly between 0.5 and 0.65.

**Limitations of this experiment.** The gallery has one photo per person; the images are small and tightly cropped, which is unlike a webcam at a door; LFW pictures are largely well-lit news photographs, so they contain little of the poor lighting that preprocessing targets; there are only 100 impostor probes, so a FAR value has a resolution of 1% and a wide confidence interval; and one random choice of identities was used. The numbers should be read as a rough operating curve, not a benchmark.

## 5.4 Experiment C: processing time and frame rate

**Protocol.** A $640 \times 480$ test frame was made from the enrolment photograph, halved to $320 \times 240$, and each stage was timed over 20 repetitions on the CPU. The frame contains one face. This is a synthetic frame, not a webcam capture.

| Stage | Mean time (ms) | Std (ms) |
|---|---|---|
| CLAHE | 2.4 | 4.8 |
| Non-local means | 150.9 | 2.5 |
| Face detection (HOG) | 28.1 | 1.3 |
| Face encoding (1 face) | 92.4 | 1.3 |

| Pipeline | Time per frame (ms) | Frame rate |
|---|---|---|
| Detect + encode | 120.5 | 8.3 FPS |
| CLAHE + NLM + detect + encode | 273.9 | 3.7 FPS |

**Findings.** Without preprocessing the system reaches about 8 frames per second, adequate for a door. Non-local means alone costs more than detection and encoding together and cuts the frame rate by more than half, while CLAHE is nearly free. Encoding time grows with the number of faces in the frame, so a crowded scene runs slower. The conditional design in Section 4.6 saves this cost by running the denoiser only when it is likely to help.

## 5.5 Experiment D: live webcam (not completed)

The webcam at `/dev/video0` returned a black frame (mean brightness about 16 of 255), so no face was detected and no live result is reported. The likely cause is a covered lens or a very dark room. The startup script now warns about this condition. A live test and an evaluation of the conditional preprocessing remain to be done.

## 5.6 Summary of results

- The pretrained model separates identities on the LFW subset, with an approximate equal error rate of 5.4% on raw images for a one-photo gallery of 30 people.
- The library default threshold of 0.6 gives 3.0% false rejects but 18% false accepts. A stricter 0.55 gives 10.3% and 3.0%.
- CLAHE helps only in dark, low-noise frames. Non-local means helps only when moderate noise is present. The two together did not help in these tests.
- Running both operators on every frame is harmful: it lowers accuracy on LFW and drops the frame rate from 8.3 to 3.7.
- Below a certain light and noise level, detection fails and no enhancement recovers it.
