# Methodology — Face Anti-Spoofing & Liveness

This project ships **two** model tracks:

1. **Notebook fallback** — runs in **Dataiku DSS** without GPU. Uses HOG + LBP-style texture statistics + sklearn logistic regression. This is what the four notebooks demonstrate.
2. **Production track** — documented here for completeness; uses monocular depth + rPPG fusion. **Not** required to run the notebooks; clearly labelled below.

---

## 1. EDA plan
- Class balance for `is_live` (target ~50/50) and the four-way `spoofing_type` (none ≈ 50%, print/screen/mask ≈ 16.7% each).
- Per-class average HSV histograms — looking for the cyan cast on `screen` spoofs and the colour-flatness on `mask` spoofs.
- Per-class HOG energy distribution (skimage.feature.hog with 9 orientations, 8×8 pixels per cell).
- Per-class LBP-uniform histogram on a 3×3 neighbourhood (scipy-based fallback when scikit-image LBP isn't available).
- Pairwise scatter of (LBP entropy) × (HSV S-channel std) — the two-feature first cut.

## 2. Feature engineering (notebook fallback)
For each 96×96 image we extract:

- **HOG vector** $\phi_{\text{HOG}} \in \mathbb{R}^{d}$ — `skimage.feature.hog(img, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2))` flattened.
- **LBP-style histogram** $\phi_{\text{LBP}} \in \mathbb{R}^{10}$ — for each pixel, compare to its 8 neighbours via `scipy.signal.convolve2d` with eight directional kernels; bin the resulting code byte into 10 uniform bins.
- **GLCM stats** $\phi_{\text{GLCM}} \in \mathbb{R}^{4}$ — contrast, dissimilarity, homogeneity, energy from `skimage.feature.graycomatrix` at distance 1, angle 0.
- **Colour summaries** $\phi_{\text{COL}} \in \mathbb{R}^{12}$ — mean and std of H, S, V channels; ratio R/B; mean of the green channel (a proxy for the rPPG band-of-interest).

Concatenated feature vector: $\phi = [\phi_{\text{HOG}}, \phi_{\text{LBP}}, \phi_{\text{GLCM}}, \phi_{\text{COL}}]$.

## 3. Classifier (notebook fallback)

Binary `is_live` head: calibrated logistic regression
$$ p(\text{live} \mid \phi) = \sigma(w^\top \phi + b), \quad \sigma(z) = \frac{1}{1+e^{-z}}. $$

Trained with L2 regularization, then **isotonic-calibrated** on a held-out fold so that reported probabilities are reliable for threshold tuning.

Multi-class `spoofing_type` head: one-vs-rest multinomial logistic regression on the same $\phi$.

## 4. Threshold setting

For the binary head we choose the operating threshold $\tau^*$ that satisfies the **APCER ≤ 1%** constraint while minimising BPCER (per ISO/IEC 30107-3). We report:

- **APCER** — Attack Presentation Classification Error Rate = fraction of attacks misclassified as live.
- **BPCER** — Bona-fide Presentation Classification Error Rate = fraction of live images misclassified as attack.
- **ACER** = (APCER + BPCER) / 2.
- **EER** — the threshold where APCER = BPCER.

## 5. Cross-validation
- 5-fold stratified by `spoofing_type` (so each fold sees all four classes proportionally).
- Held-out 20% test set, never touched until `04_eval.ipynb`.

## 6. Production track (documented, not implemented in notebooks)

> The notebooks deliberately skip this so they remain Dataiku-friendly. The production track lives at `src/liveness_detect/models.py::train_production_pipeline` (stub) and would replace the HOG+LBP block with:

### 6.1 Monocular depth (MiDaS small, ONNX Runtime CPU)
We estimate a per-pixel depth map $D(x,y)$ on the face crop. For a real face, the central nose region is closer than the cheeks, giving a characteristic depth variance $\sigma_D^2$. For a flat print or screen, $\sigma_D^2 \to 0$. The depth-feature score:

$$ s_{\text{depth}} = \log\left(\frac{\sigma_D^2 + \epsilon}{\sigma_{D,\text{flat}}^2 + \epsilon}\right). $$

### 6.2 Remote photoplethysmography (rPPG)
On a short capture window of $T \approx 3\,\text{s}$ at 30 fps, we extract the mean green-channel intensity per frame to build a 1-D signal $g(t)$. After a 0.7–4 Hz bandpass (Butterworth order 4), the power-spectral-density at the heart-rate band gives a liveness score:

$$ s_{\text{rPPG}} = \int_{0.7}^{4.0} |\mathcal{F}\{g(t)\}|^2\, df. $$

A live face shows a clear pulse peak; a print, screen, or static mask does not.

### 6.3 Late fusion
$$ p(\text{live}) = \sigma\left(\alpha\, s_{\text{depth}} + \beta\, s_{\text{rPPG}} + \gamma\, \text{LR}(\phi_{\text{HOG+LBP}})\right) $$

with $(\alpha, \beta, \gamma)$ fit by logistic regression on the validation fold.

## 7. Interpretability
- **Global:** logistic-regression coefficients on $\phi$ (the fallback) — which texture / colour bands carry the signal.
- **Local:** for any failed live image, return the top-3 contributing features (e.g. *"cyan tint suggests screen replay"*, *"texture homogeneity unusually high — possible mask"*).
- **Production:** depth + rPPG are intrinsically interpretable scalars.

## 8. References
- ISO/IEC 30107-3:2017 — *Biometric presentation attack detection — Part 3: Testing and reporting.*
- Boulkenafet, Komulainen, Hadid — *Face anti-spoofing using speeded-up robust features and Fisher vector encoding*, IEEE SPL 2017.
- Wang et al., *Deep spatial gradient and temporal depth learning for face anti-spoofing*, CVPR 2020.
- Chen, McDuff — *DeepPhys: Video-based physiological measurement using convolutional attention networks*, ECCV 2018.
- Ranftl et al., *Towards Robust Monocular Depth Estimation* (MiDaS), TPAMI 2022.
- Ojala, Pietikäinen — *Multiresolution gray-scale and rotation invariant texture classification with local binary patterns*, TPAMI 2002.
