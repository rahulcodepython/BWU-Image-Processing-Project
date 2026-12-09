# 3. Preliminaries

## 3.1 Notation

A video frame is an array $I \in \{0,\dots,255\}^{H \times W \times 3}$. OpenCV stores channels in BGR order, while the recognition library expects RGB, so a conversion is needed before encoding. A detector returns a set of boxes $B = \{(t, r, b, l)\}$ giving top, right, bottom and left edges.

An encoder $f$ maps an aligned face crop to an embedding $\mathbf{e} = f(\text{face}) \in \mathbb{R}^{128}$. The gallery of enrolled people is $G = \{(n_k, \mathbf{e}_k)\}_{k=1}^{K}$, where $n_k$ is an identity name and $\mathbf{e}_k$ its embedding. In the base application the file name of each enrolment photo, without extension, is the identity.

## 3.2 Distance and decision rule

The dissimilarity between a probe embedding $\mathbf{e}$ and an enrolled embedding is the Euclidean distance

$$ d(\mathbf{e}, \mathbf{e}_k) = \lVert \mathbf{e} - \mathbf{e}_k \rVert_2 . $$

The system finds the nearest enrolled identity

$$ k^{*} = \arg\min_{k} \, d(\mathbf{e}, \mathbf{e}_k) $$

and grants access only if the distance does not exceed a threshold $\tau$:

$$ \text{decision}(\mathbf{e}) = \begin{cases} \text{grant } n_{k^*} & \text{if } d(\mathbf{e}, \mathbf{e}_{k^*}) \le \tau, \\ \text{deny (unknown)} & \text{otherwise.} \end{cases} $$

The face_recognition library uses $\tau = 0.6$ by default. Lowering $\tau$ makes the system stricter. This is a *1-to-N open-set* decision, and it differs from closed-set identification, which would always return the nearest person.

## 3.3 Error measures

Let $P_g$ be probes of enrolled people (genuine) and $P_i$ probes of people who are not enrolled (impostors).

- **False reject rate (FRR).** The fraction of genuine probes that are not granted *as the correct person*, either because the nearest identity is wrong or because the distance exceeds $\tau$:
$$ \text{FRR}(\tau) = \frac{1}{|P_g|} \sum_{p \in P_g} \mathbb{1}\left[\neg\left(k^*(p) = \text{id}(p) \wedge d_{k^*}(p) \le \tau\right)\right]. $$
- **False accept rate (FAR).** The fraction of impostor probes that are granted:
$$ \text{FAR}(\tau) = \frac{1}{|P_i|} \sum_{p \in P_i} \mathbb{1}\left[d_{k^*}(p) \le \tau\right]. $$
- **Equal error rate (EER).** The operating point at which FRR equals FAR. It summarises a trade-off curve in one number.
- **Detector hit rate.** The fraction of images in which the face detector returns a face.
- **Throughput.** Frames per second, computed as $1000 / T$ with $T$ the mean per-frame time in milliseconds.
- **Match distance.** Used in the degradation study, where one clean enrolment image is compared with degraded versions of the same face. A smaller distance means the degradation harmed recognition less.

## 3.4 Components

| Component | Role |
|---|---|
| Python 3 and a virtual environment | Isolated runtime; no system-wide install |
| OpenCV (opencv-contrib-python) | Webcam capture, resizing, colour conversion, CLAHE, denoising, drawing |
| dlib | HOG face detector, landmark predictor, ResNet-style face encoder |
| face_recognition (ageitgey) | Python interface to dlib for detection, encoding and distance |
| face_recognition_models | Pretrained dlib model files (`.dat`) |
| NumPy, Pillow | Array handling and image display |
| Tkinter | Graphical interface of the base application |
| scikit-learn | Downloading the LFW dataset for evaluation |

## 3.5 Enhancement operators

**CLAHE.** The frame is converted from BGR to the CIE LAB colour space. The lightness channel $L$ is divided into an $8 \times 8$ grid of tiles; the histogram of each tile is clipped at a limit (here a clip limit of 3.0) and equalised, and neighbouring tiles are blended by bilinear interpolation to avoid visible seams. The colour channels are left unchanged, so hue is preserved while local contrast increases.

**Non-local means (NLM).** For each pixel $p$, the output is
$$ \hat{u}(p) = \frac{1}{C(p)} \sum_{q} w(p,q)\, u(q), \qquad w(p,q) = \exp\!\left(-\frac{\lVert N(p) - N(q) \rVert^2}{h^2}\right), $$
where $N(\cdot)$ is a small patch around a pixel, $h$ controls filtering strength, and $C(p)$ normalises the weights. The OpenCV implementation `fastNlMeansDenoisingColored` was used with filter strengths $h = 7$ for luminance and colour, a $7 \times 7$ patch and a $21 \times 21$ search window.

## 3.6 Experimental data

The enrolment photo `Profile.png` ($866 \times 1154$ pixels) was used for the degradation study. The LFW subset was obtained with scikit-learn's `fetch_lfw_people(min_faces_per_person=20, color=True, resize=1.0)`, which returns 3,023 colour face crops of $125 \times 94$ pixels belonging to 62 people.
