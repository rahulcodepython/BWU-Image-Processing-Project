# 1. Introduction

## 1.1 Background and motivation

Controlling who may enter a building, a laboratory or a device is one of the oldest security problems. The classic solutions rest on something a person *knows*, such as a password or PIN, or something a person *has*, such as a key, card or badge. Both factors share a weakness: they are properties of the credential and not of the person. A badge can be lent to a colleague, copied, left on a desk or stolen, and a password can be shared or guessed. Biometric authentication addresses this weakness by using something a person *is*. Among the available traits (fingerprint, iris, voice, gait, face), the face has practical advantages for entrances. It can be captured at a distance, without contact and without the user stopping to place a finger on a sensor, using hardware that is already cheap and widely available. A short video of a person approaching a door contains enough information for a decision.

Over the past decade, recognition accuracy has improved sharply. Deep convolutional networks trained on millions of face images map a face to a compact vector in which images of the same person lie close together [7]–[10]. On the Labeled Faces in the Wild benchmark [15], such systems exceed 99% verification accuracy under the benchmark protocol. Pretrained models are now freely available, which makes a working prototype achievable by a student or a small team without training data or a GPU.

## 1.2 Problem statement

A usable access-control system has to solve three problems at once.

1. **Speed.** Faces must be found and identified in a live video stream fast enough that the user does not wait. A frame rate of a few frames per second is acceptable for a door, but a rate below one is not.
2. **Open-set decision.** The system does not only pick the most similar enrolled person. It must also reject people who are not enrolled. This is *open-set* recognition, and the error rates that matter are the false accept rate (a stranger is let in) and the false reject rate (an authorised person is turned away). The two trade off against each other through the decision threshold.
3. **Robustness to capture conditions.** Entrances are often dim, backlit or watched by a low-cost sensor that adds noise. Recognition models are usually benchmarked on well-lit images, so it is unclear how much a deployment suffers under poor conditions and whether cheap image enhancement helps.

## 1.3 Approach

Rather than train a recognition network, this work builds on a public open-source application, FaceRecognitionAccessControl, which uses the pretrained dlib model through the face_recognition library. That application captures webcam video, recognises faces and records an access time. We extend it with the parts an access-control system needs and the original lacks: an explicit granted or denied decision with an unknown-face label, a structured event log, a preprocessing stage for lighting correction and noise removal, and an automatic environment checker. We then measure the system, including the effect of preprocessing, instead of assuming it helps.

## 1.4 Contributions

1. A working real-time access-control pipeline for a CPU-only machine and a standard webcam, assembled from public components.
2. A measured evaluation on a 30-person gallery drawn from Labeled Faces in the Wild, reporting false accept and false reject rates across thresholds, and a controlled study of brightness and noise.
3. An honest finding about preprocessing: contrast-limited adaptive histogram equalization (CLAHE) and non-local means denoising do not generally lower the match distance, and they cost a large share of the frame budget. Their useful role is narrow.
4. A startup script that checks, installs and configures all requirements inside a virtual environment and then launches the program.
5. A statement of limitations, chiefly the absence of liveness detection and the small size of the evaluation.

## 1.5 Organisation

Section 2 reviews related work. Section 3 defines the notation, components and evaluation measures. Section 4 describes the proposed system. Section 5 reports the experiments. Section 6 concludes.
